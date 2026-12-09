"""The l1 coupling through a subsampled Fourier adjoint (0.3.6 fold-in).

g = lam ||x||_1 with K = FFTMask makes the dual domain ||K^T y||_inf <= lam.
0.3.4 decided it on the float32 adjoint with no rounding allowance, and a
Gaussian right-hand side at N = 1024 returned `solved` with a witness 4.4e-6
lam outside the domain in float64. Since 2026-12-09 the coupling of every L1
family is also decided on the operator's own adjoint recomputed in float64
(products only: no index, symbol or class is read). These tests check,
against NumPy float64 on the REPRESENTED float32 witness:

* the coupling decision (recover=False) is the float64 decision, including on
  witnesses the float32 test accepts and float64 rejects (old false passes).
* the decision and the float64 ratio agree under eager (disable_jit), jit,
  vmap and jit(vmap), and the ratio is rounded upward.
* every certifying dual the evaluator returns (recover=True) is inside the
  float64 domain, scaled fallback included, in every transform.
* solve_instance / solve_many_results never return `solved` with an
  out-of-domain witness on such an instance.
* every operator gets the float64 decision, an operator whose adjoint cannot
  run in float64 keeps the float32 decision, and global x64 stays off.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ocs

N = 1024
LAM = float(np.float32(1e-3))
EPS32 = float(np.finfo(np.float32).eps)
# The NumPy reference is another float64 transform: a certified witness is
# inside up to that reference's own rounding, far below any float32 effect.
REFERENCE_ROUNDING = 1e-12


def _idx(n=N, seed=0):
    return np.sort(np.random.default_rng(seed).choice(n, n // 4, replace=False))


def _adj64(idx, n, y):
    y = np.asarray(y, np.float64)
    m = len(idx)
    spec = np.zeros(n, np.complex128)
    spec[idx] = y[:m] + 1j * y[m:]
    return np.fft.ifft(spec, norm="ortho").real


def _fwd64(idx, x):
    c = np.fft.fft(np.asarray(x, np.float64), norm="ortho")[idx]
    return np.r_[c.real, c.imag]


def _plain(idx, n, y, lam=LAM):
    """max |K^T y| / lam in NumPy float64 on the represented witness."""
    return float(np.abs(_adj64(idx, n, np.asarray(y, np.float64))).max() / lam)


def _family(idx, n, lam=LAM):
    x = ocs.Variable(n)
    F = ocs.FFTMask(idx, n)
    fam = ocs.minimize([ocs.l1(x, lam), ocs.least_squares(F @ x - ocs.Parameter("b"))])
    return fam


def _float32_old_test(idx, n, y, lam=LAM):
    """0.3.4's decision: max|-K^T y| <= lam on the jitted float32 adjoint."""
    F = ocs.FFTMask(idx, n)
    kty = jax.jit(F.rmatvec)(jnp.asarray(y, jnp.float32))
    return bool(jnp.all(jnp.isfinite(kty)) & (jnp.max(jnp.abs(-kty)) <= jnp.float32(lam)))


@pytest.fixture(scope="module")
def instance():
    """A Gaussian right-hand side (lam/lam_max ~ 6e-4) and a witness that the
    float32 test accepts while float64 places it outside the domain, built the
    way the ray search builds its top: a = (lam / peak32) (1 - 64 eps32) along
    a residual direction of a lasso iterate (heavy cancellation in K^T y)."""
    idx = _idx(N, 0)
    rm = jax.jit(ocs.FFTMask(idx, N).rmatvec)
    for seed in range(8):
        b = np.random.default_rng(1000 + seed).standard_normal(2 * len(idx)).astype(np.float32)
        b64 = b.astype(np.float64)
        x = np.zeros(N)
        for t in range(600):
            v = x - _adj64(idx, N, _fwd64(idx, x) - b64)
            x = np.sign(v) * np.maximum(np.abs(v) - LAM, 0.0)
            if t < 30:
                continue
            ydir = (_fwd64(idx, x) - b64).astype(np.float32)
            peak32 = np.float32(jnp.max(jnp.abs(rm(jnp.asarray(ydir)))))
            a = np.float32(np.float32(LAM) / peak32) * np.float32(1.0 - 64.0 * EPS32)
            y = (a * ydir).astype(np.float32)
            if _float32_old_test(idx, N, y) and _plain(idx, N, y) > 1.0:
                s0 = LAM / np.abs(_adj64(idx, N, ydir)).max()
                return dict(idx=idx, b=b, x=x.astype(np.float32), y_bad=y, ydir=ydir,
                            s0=s0, seed=seed, iterate=t)
    pytest.fail("no float32-accepted, float64-rejected witness found")


def _pack(instance):
    fam = _family(instance["idx"], N)
    comp = fam.compile(tol=1e-3, max_blocks=50)
    data = {"b": jnp.asarray(instance["b"])}
    return comp, data


def test_float64_decision_is_traced_and_labelled(instance):
    comp, data = _pack(instance)
    rep = comp.objective_bound(instance["x"], instance["y_bad"], data, recover=False)
    assert rep["coupling_arithmetic_guard"] == "float64_adjoint_products"
    assert rep["assessment_uses_float64"] is True
    assert rep["arithmetic"] == "mixed"
    assert not jax.config.jax_enable_x64


def test_old_false_pass_is_refused(instance):
    comp, data = _pack(instance)
    y = instance["y_bad"]
    assert _float32_old_test(instance["idx"], N, y)          # 0.3.4 accepted it
    plain = _plain(instance["idx"], N, y)
    assert plain > 1.0
    rep = comp.objective_bound(instance["x"], y, data, recover=False)
    assert rep["objective_lower_bound_available"] is False
    assert "coupling" in rep["supplied_dual_status"]
    assert plain <= rep["l1_supplied_ratio_float64"] <= plain * (1 + 1e-6)
    # The measured float32-to-float64 discrepancy of the witness's adjoint
    # covers this rounding-level miss, which lets a ray search scale such a
    # point inside the domain.
    assert plain - 1.0 <= rep["l1_supplied_allowance_float32"]


def _witnesses(instance):
    """Represented witnesses around the boundary, with their NumPy truth."""
    ys, truth = [], []
    for k in (-300, -40, -8, 8, 40, 300):
        y = (instance["s0"] * (1.0 + k * 1e-6) * instance["ydir"]).astype(np.float32)
        plain = _plain(instance["idx"], N, y)
        ys.append(y)
        truth.append((plain <= 1.0, plain))
    ys.append(instance["y_bad"])
    truth.append((False, _plain(instance["idx"], N, instance["y_bad"])))
    return ys, truth


def _decisions_scalar(comp, x, ys, data):
    return [comp.objective_bound(x, y, data, recover=False) for y in ys]


def test_decision_and_ratio_agree_under_eager_jit_vmap(instance):
    comp, data = _pack(instance)
    x = jnp.asarray(instance["x"])
    ys, truth = _witnesses(instance)
    with jax.disable_jit():
        eager = _decisions_scalar(comp, x, ys, data)
    jitted = _decisions_scalar(comp, x, ys, data)
    count = len(ys)
    xb = jnp.stack([x] * count)
    yb = jnp.stack([jnp.asarray(y) for y in ys])
    dense = jax.vmap(comp._resolve_dense)({"b": jnp.stack([data["b"]] * count)})
    vm, _dual = comp._objective_bound_many(xb, yb, dense, 32, return_dual=True)
    jvm, _jdual = jax.jit(lambda a, b_, d: comp._objective_bound_many(a, b_, d, 32, return_dual=True))(xb, yb, dense)
    for i, (inside, plain) in enumerate(truth):
        # The decision is the float64 decision AND the unchanged float32 test.
        # Batched transforms may round the float32 FFT differently, so only
        # the float64 half is required to agree across all four transforms.
        assert eager[i]["supplied_dual_available"] == jitted[i]["supplied_dual_available"], i
        if jitted[i]["supplied_dual_available"]:
            assert inside, i
        if inside and _float32_old_test(instance["idx"], N, ys[i]):
            assert jitted[i]["supplied_dual_available"] is True, i
        for name, rep in (("eager", eager[i]), ("jit", jitted[i])):
            assert plain <= rep["l1_supplied_ratio_float64"] <= plain * (1 + 1e-6), (name, i)
            assert 0.0 <= rep["l1_supplied_allowance_float32"] < float("inf"), (name, i)
        for name, rep in (("vmap", vm), ("jit_vmap", jvm)):
            got = bool(rep["supplied_dual_available"][i])
            if got:
                assert inside, (name, i)
            ratio = float(rep["l1_supplied_ratio_float64"][i])
            assert plain <= ratio <= plain * (1 + 1e-6), (name, i)
            assert 0.0 <= float(rep["l1_supplied_allowance_float32"][i]) < float("inf"), (name, i)
        if not inside:
            assert eager[i]["supplied_dual_available"] is False
    assert not jax.config.jax_enable_x64


def _check_dual(instance, dual, lower):
    dual = np.asarray(dual)
    assert dual.dtype == np.float32
    assert _plain(instance["idx"], N, dual) <= 1.0 + REFERENCE_ROUNDING
    d64 = -instance["b"].astype(np.float64) @ dual.astype(np.float64) - .5 * float(dual.astype(np.float64) @ dual.astype(np.float64))
    assert lower <= d64 + 1e-5 * max(1.0, abs(d64))


def test_returned_certifying_duals_are_inside_in_every_transform(instance):
    comp, data = _pack(instance)
    x = jnp.asarray(instance["x"])
    ys, _truth = _witnesses(instance)
    with jax.disable_jit():
        eager = [comp.objective_bound(x, y, data, return_dual=True) for y in ys]
    jitted = [comp.objective_bound(x, y, data, return_dual=True) for y in ys]
    count = len(ys)
    xb = jnp.stack([x] * count)
    yb = jnp.stack([jnp.asarray(y) for y in ys])
    dense = jax.vmap(comp._resolve_dense)({"b": jnp.stack([data["b"]] * count)})
    vm, vdual = comp._objective_bound_many(xb, yb, dense, 32, return_dual=True)
    jvm, jdual = jax.jit(lambda a, b_, d: comp._objective_bound_many(a, b_, d, 32, return_dual=True))(xb, yb, dense)
    engaged = 0
    for i in range(count):
        for rep in (eager[i], jitted[i]):
            if rep["objective_lower_bound_available"]:
                _check_dual(instance, rep["certifying_dual"], rep["objective_lower_bound"])
            engaged += int(rep["l1_scaled_engaged"]) + int(rep["l1_corrected_engaged"])
        for rep, dual in ((vm, vdual), (jvm, jdual)):
            if bool(rep["objective_lower_bound_available"][i]):
                _check_dual(instance, dual[i], float(rep["objective_lower_bound"][i]))
            engaged += int(np.sum(np.asarray(rep["l1_scaled_engaged"][i])))
            engaged += int(np.sum(np.asarray(rep["l1_corrected_engaged"][i])))
    # Every witness here sits at the float32 boundary. The bound must still be
    # available from at least one of them.
    assert any(r["objective_lower_bound_available"] for r in jitted)
    assert jitted[-1]["objective_lower_bound_available"]      # the old false pass, recovered inside
    print("scaled-fallback engagements across transforms:", engaged)
    assert not jax.config.jax_enable_x64


def test_solves_never_return_an_out_of_domain_witness(instance):
    comp = _family(instance["idx"], N).compile(tol=1e-3, max_blocks=2000)
    b = instance["b"]
    s = comp.solve_instance({"b": jnp.asarray(b)})
    if s.status == "solved":
        _check_dual(instance, s.y, s.objective_lower_bound)
        rep = comp.objective_bound(s.x, s.y, {"b": jnp.asarray(b)}, recover=False)
        assert rep["objective_lower_bound_available"] is True
    b2 = (b + np.float32(0.01) * np.random.default_rng(7).standard_normal(b.shape).astype(np.float32)).astype(np.float32)
    rows = comp.solve_many_results({"b": jnp.stack([jnp.asarray(b), jnp.asarray(b2)])})
    for row, bb in zip(rows, (b, b2)):
        if row.status == "solved":
            inst = dict(instance, b=bb)
            _check_dual(inst, row.y, row.objective_lower_bound)
    assert not jax.config.jax_enable_x64


class Float32Adjoint(ocs.FFTMask):
    """The same operator, with an adjoint that cannot be evaluated in float64."""

    def rmatvec(self, u):
        return super().rmatvec(jnp.asarray(u, jnp.float32))


def test_every_operator_gets_the_float64_decision():
    """No operator class is singled out: a Dense l1 family and a Fourier
    nonnegative family get the float64 decision too, and an operator whose
    adjoint cannot run in float64 keeps the float32 decision alone."""
    rng = np.random.default_rng(3)
    A = rng.standard_normal((12, 8)).astype(np.float32)
    b = rng.standard_normal(12).astype(np.float32)
    x = ocs.Variable(8)
    fam = ocs.minimize([ocs.l1(x, 0.1), ocs.least_squares(ocs.Dense(A) @ x - ocs.Parameter("b"))])
    comp = fam.compile(tol=1e-3, max_blocks=20)
    rep = comp.objective_bound(jnp.zeros(8), jnp.zeros(12), {"b": jnp.asarray(b)}, recover=False)
    assert rep["coupling_arithmetic_guard"] == "float64_adjoint_products"
    assert rep["objective_lower_bound_available"] and rep["l1_supplied_ratio_float64"] < 1e-30
    idx = _idx(64, 0)
    v = ocs.Variable(64)
    fam2 = ocs.minimize([ocs.nonneg(v), ocs.least_squares(ocs.FFTMask(idx, 64) @ v - ocs.Parameter("b"))])
    comp2 = fam2.compile(tol=1e-3, max_blocks=20)
    rep2 = comp2.objective_bound(jnp.zeros(64), jnp.zeros(2 * len(idx)), {"b": jnp.zeros(2 * len(idx), jnp.float32)}, recover=False)
    assert rep2["coupling_arithmetic_guard"] == "float64_adjoint_products"
    assert rep2["objective_lower_bound_available"]
    assert not any(k.startswith("l1_") for k in rep2)
    fam3 = ocs.minimize([ocs.l1(v, LAM), ocs.least_squares(Float32Adjoint(idx, 64) @ v - ocs.Parameter("b"))])
    comp3 = fam3.compile(tol=1e-3, max_blocks=20)
    rep3 = comp3.objective_bound(jnp.zeros(64), jnp.zeros(2 * len(idx)), {"b": jnp.zeros(2 * len(idx), jnp.float32)}, recover=False)
    assert rep3["coupling_arithmetic_guard"] == "operator_callback_arithmetic"
    assert rep3["arithmetic"] == "float32" and rep3["n_float64_adjoints"] == 0
    assert rep3["objective_lower_bound_available"]
    assert not any(k.startswith("l1_") for k in rep3)
    assert not jax.config.jax_enable_x64


def test_real_fft_path_and_index_contract():
    """The assessment's float64 adjoint is the operator's own adjoint on the
    real FFT implementation too, and a non-unique index set is decided the
    same way (only products are used, so no index fact is consulted)."""
    n = 512
    idx = _idx(n, 1)
    rng = np.random.default_rng(11)
    y = (1e-4 * rng.standard_normal(2 * len(idx))).astype(np.float32)
    for real_fft in (False, True):
        x = ocs.Variable(n)
        F = ocs.FFTMask(idx, n, real_fft=real_fft)
        k32 = np.asarray(jax.jit(F.rmatvec)(jnp.asarray(y)), np.float64)
        assert np.max(np.abs(k32 - _adj64(idx, n, y))) <= 1e-6 * np.max(np.abs(k32))
        fam = ocs.minimize([ocs.l1(x, LAM), ocs.least_squares(F @ x - ocs.Parameter("b"))])
        comp = fam.compile(tol=1e-3, max_blocks=20)
        rep = comp.objective_bound(jnp.zeros(n), jnp.asarray(y), {"b": jnp.zeros(2 * len(idx), jnp.float32)},
                                   recover=False)
        plain = _plain(idx, n, y)
        assert rep["coupling_arithmetic_guard"] == "float64_adjoint_products"
        assert plain <= rep["l1_supplied_ratio_float64"] <= plain * (1 + 1e-6)
        assert rep["supplied_dual_available"] == bool(plain <= 1.0 and _float32_old_test(idx, n, y))
    dup = np.r_[idx, idx[:3]]
    x = ocs.Variable(n)
    fam = ocs.minimize([ocs.l1(x, LAM), ocs.least_squares(ocs.FFTMask(dup, n) @ x - ocs.Parameter("b"))])
    comp = fam.compile(tol=1e-3, max_blocks=20)
    rep = comp.objective_bound(jnp.zeros(n), jnp.zeros(2 * len(dup), jnp.float32),
                               {"b": jnp.zeros(2 * len(dup), jnp.float32)}, recover=False)
    assert rep["coupling_arithmetic_guard"] == "float64_adjoint_products"
    assert rep["supplied_dual_available"]
