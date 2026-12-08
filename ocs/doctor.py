"""First-run check: what OCS found, and one small solve on it.

    python -m ocs.doctor          # prints the report and a one-line verdict
    import ocs; ocs.doctor()      # the same from Python; returns the report dict

The report names the OCS, JAX and jaxlib versions, the JAX platform and its
devices, the CUDA driver and GPU model and memory when ``nvidia-smi`` is on the
path, the CPU count, the ``OCS_DEVICE`` setting and the compile-cache
directory.  The smoke solve is the documentation's hello world, a three-variable
nonnegative least squares, run on the device JAX picked: it reports the first
call (which includes compilation), the median of three warm calls, the status
and the residual.  The verdict is ``passed`` when that solve returns
``solved`` at the tolerance 1e-3.  Nothing here changes how a solve runs.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from statistics import median

from . import _device


def _nvidia_smi() -> dict:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False}
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return {"available": False}
    if out.returncode != 0 or not out.stdout.strip():
        return {"available": False}
    gpus = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append({"name": parts[0], "memory": parts[1], "driver": parts[2]})
    return {"available": True, "gpus": gpus}


def _devices() -> dict:
    import jax  # noqa: PLC0415
    devs = jax.devices()
    first = devs[0]
    try:
        stats = first.memory_stats() or {}
    except Exception:
        stats = {}
    limit = stats.get("bytes_limit")
    return {
        "platform": first.platform,
        "count": len(devs),
        "kind": str(getattr(first, "device_kind", first.platform)),
        "memory_limit_gib": (float(limit) / 2**30) if limit else None,
    }


def _smoke(tol: float = 1e-3) -> dict:
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    import ocs  # noqa: PLC0415

    weights = jnp.array([1.0, 2.0, 3.0])
    K = ocs.LinearOperator.from_forward(lambda v: weights * v, n=3, m=3)
    x = ocs.Variable(3)
    family = ocs.minimize([ocs.nonneg(x), ocs.least_squares(K @ x - ocs.Parameter("b"))])
    data = {"b": jnp.array([-1.0, 2.0, 3.0])}
    t0 = time.perf_counter()
    compiled = family.compile(tol=tol)
    sol = compiled.solve_instance(data)
    jax.block_until_ready(sol.x)
    first = time.perf_counter() - t0
    warm = []
    for _ in range(3):
        t1 = time.perf_counter()
        sol = compiled.solve_instance(data)
        jax.block_until_ready(sol.x)
        warm.append(time.perf_counter() - t1)
    return {
        "status": str(sol.status),
        "residual": float(sol.residual),
        "iterations": int(sol.iters),
        "first_call_s": first,
        "warm_s": float(median(warm)),
        "x": [float(v) for v in sol.x],
        "passed": str(sol.status) == "solved" and float(sol.residual) <= tol,
    }


def doctor(*, smoke: bool = True, print_report: bool = True) -> dict:
    """Collect the environment report and run the smoke solve; return the dict."""
    import jax  # noqa: PLC0415
    import jaxlib  # noqa: PLC0415
    import ocs  # noqa: PLC0415

    report = {
        "ocs": ocs.__version__,
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "ocs_device": _device.requested_device(),
        "jax_platforms_env": os.environ.get("JAX_PLATFORMS"),
        "compile_cache_dir": _device.cache_dir() if _device.cache_enabled() else None,
        "cpu_count": os.cpu_count(),
        "nvidia_smi": _nvidia_smi(),
    }
    try:
        report["devices"] = _devices()
        report["device_error"] = None
    except Exception as exc:  # JAX found no usable backend
        report["devices"] = None
        report["device_error"] = f"{type(exc).__name__}: {exc}"
    if smoke and report["devices"] is not None:
        try:
            report["smoke"] = _smoke()
        except Exception as exc:
            report["smoke"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    else:
        report["smoke"] = None
    report["verdict"] = _verdict(report)
    if print_report:
        print(format_report(report))
    return report


def _verdict(report: dict) -> str:
    devs = report.get("devices")
    if devs is None:
        return "no JAX backend found: " + str(report.get("device_error"))
    where = "GPU found" if devs["platform"] in ("gpu", "cuda", "rocm") else "CPU only"
    smoke = report.get("smoke")
    if smoke is None:
        return f"{where}, smoke solve not run"
    return f"{where}, smoke solve {'passed' if smoke.get('passed') else 'FAILED'}"


def format_report(report: dict) -> str:
    rows = [
        ("ocs", report["ocs"]),
        ("python", report["python"]),
        ("jax / jaxlib", f"{report['jax']} / {report['jaxlib']}"),
        ("OCS_DEVICE", report["ocs_device"] + (f" (JAX_PLATFORMS={report['jax_platforms_env']})"
                                               if report["jax_platforms_env"] else "")),
        ("compile cache", report["compile_cache_dir"] or "off"),
        ("cpu count", str(report["cpu_count"])),
    ]
    smi = report["nvidia_smi"]
    if smi.get("available"):
        for i, g in enumerate(smi["gpus"]):
            rows.append((f"nvidia-smi gpu {i}", f"{g['name']}, {g['memory']}, driver {g['driver']}"))
    else:
        rows.append(("nvidia-smi", "not found"))
    devs = report["devices"]
    if devs is None:
        rows.append(("jax devices", "none: " + str(report["device_error"])))
    else:
        mem = f", {devs['memory_limit_gib']:.1f} GiB" if devs["memory_limit_gib"] else ""
        rows.append(("jax devices", f"{devs['count']} x {devs['kind']} ({devs['platform']}{mem})"))
    smoke = report.get("smoke")
    if smoke:
        if "error" in smoke:
            rows.append(("smoke solve", "error: " + smoke["error"]))
        else:
            rows.append(("smoke solve", f"{smoke['status']}, residual {smoke['residual']:.2e}, "
                                        f"{smoke['iterations']} iterations"))
            rows.append(("first call / warm", f"{smoke['first_call_s']:.2f} s / {smoke['warm_s']*1e3:.1f} ms"))
    width = max(len(k) for k, _ in rows)
    lines = [f"  {k:<{width}}  {v}" for k, v in rows]
    return "OCS doctor\n" + "\n".join(lines) + f"\n  verdict: {report['verdict']}"


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    smoke = "--no-smoke" not in args
    report = doctor(smoke=smoke, print_report=True)
    return 0 if report["verdict"].endswith("passed") or (not smoke and report["devices"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
