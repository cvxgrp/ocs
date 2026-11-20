"""The first-run doctor, the OCS_DEVICE override and the persistent compile cache.

These run on whatever device JAX finds (the doctor reports it) and in
subprocesses where the environment must be set before JAX starts.
Run: python -m pytest tests/test_doctor.py
"""
import json
import os
import subprocess
import sys

import ocs
from ocs import doctor as doctor_module
from ocs import _device

HELLO = """
import json, os, time
import jax, jax.numpy as jnp
import ocs
weights = jnp.array([1.0, 2.0, 3.0])
K = ocs.LinearOperator.from_forward(lambda v: weights * v, n=3, m=3)
x = ocs.Variable(3)
family = ocs.minimize([ocs.nonneg(x), ocs.least_squares(K @ x - ocs.Parameter("b"))])
t0 = time.perf_counter()
sol = family.compile(tol=1e-3).solve_instance({"b": jnp.array([-1.0, 2.0, 3.0])})
jax.block_until_ready(sol.x)
print(json.dumps({"platform": jax.devices()[0].platform, "status": str(sol.status),
                  "residual": float(sol.residual), "first_s": time.perf_counter() - t0,
                  "cache_dir": jax.config.jax_compilation_cache_dir}))
"""


def _run(env_extra, code=HELLO):
    env = dict(os.environ)
    env.pop("JAX_PLATFORMS", None)
    env.update(env_extra)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_doctor_report_and_verdict():
    report = doctor_module.doctor(print_report=False)
    assert report["ocs"] == ocs.__version__
    assert report["devices"] is not None, report["device_error"]
    assert report["smoke"]["passed"], report["smoke"]
    assert report["verdict"].endswith("smoke solve passed")
    text = doctor_module.format_report(report)
    assert "verdict:" in text and "first call / warm" in text


def test_doctor_main_exit_code():
    assert doctor_module.main([]) == 0


def test_requested_device_validation(monkeypatch):
    monkeypatch.setenv("OCS_DEVICE", "tpu")
    try:
        _device.requested_device()
    except ValueError as exc:
        assert "OCS_DEVICE" in str(exc)
    else:
        raise AssertionError("an unknown OCS_DEVICE must be rejected")
    monkeypatch.setenv("OCS_DEVICE", "")
    assert _device.requested_device() == "auto"


def test_ocs_device_cpu_hides_the_gpu():
    res = _run({"OCS_DEVICE": "cpu"})
    assert res["platform"] == "cpu", res
    assert res["status"] == "solved" and res["residual"] <= 1e-3, res


def test_use_device_after_jax_started_raises():
    import jax
    jax.devices()  # initializes the backends
    try:
        _device.use_device("cpu")
    except RuntimeError as exc:
        assert "already initialized" in str(exc)
    else:
        raise AssertionError("use_device must refuse once JAX has started")


def test_compile_cache_round_trip(tmp_path):
    cache = str(tmp_path / "jax_cache")
    env = {"OCS_DEVICE": "cpu", "OCS_CACHE_DIR": cache, "OCS_COMPILE_CACHE_MIN_SECS": "0"}
    first = _run(env)
    assert first["cache_dir"] == cache, first
    assert first["status"] == "solved"
    entries = [p for p in os.listdir(cache) if not p.startswith(".")]
    assert entries, "the first run must leave compiled executables in the cache"
    second = _run(env)
    assert second["status"] == "solved" and second["residual"] <= 1e-3


def test_compile_cache_can_be_turned_off():
    res = _run({"OCS_DEVICE": "cpu", "OCS_COMPILE_CACHE": "0"})
    assert res["cache_dir"] in (None, ""), res
    assert res["status"] == "solved"
