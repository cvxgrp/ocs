"""PDHG-then-ADMM imaging variant, accuracy="relative_residuals" (e-stop-res).

The residuals at a checked pair (x, w) are those the general path defines for
the family's blocks: the smooth data block 1/2||F x - b||^2 (dual recovered
from x), the isotropic TV block lam ||D x||_{2,1} and the nonnegative primal
block.  They are checked against ``make_pair_residual_components`` with
independent dense scaffolding for F and D, for invariance under the paper's
rescaling, for independence of the slab width, and on small CPU solves of the
variant at its own check schedule, with the certified gap kept by name.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ocs.prox.library import GroupL2, NonNeg, SumSquares
from ocs.solver import imaging_streamed
from ocs.solver.imaging_streamed import StreamingImaging
from ocs.solver.stopping import make_pair_residual_components

SHAPE = (4, 3, 5)          # not cubic, so an axis mix-up cannot cancel
LAM = 0.0625         # dyadic, so the family (float32 lam) and GroupL2 (float64) agree


def data(shape=SHAPE, seed=0):
    rng = np.random.default_rng(seed)
    n = int(np.prod(shape))
    idx = np.sort(rng.choice(np.arange(1, n), int(.4 * n), replace=False))
    phantom = np.zeros(shape, np.float32)
    D, H, W = shape
    phantom[D // 4:D // 2 + 1, 1:H - 1, 1:W - 1] = 1.0
    phantom[D // 2:, :H // 2 + 1, W // 2:] += .5
    z = np.fft.fft(phantom.reshape(-1).astype(np.float64), norm="ortho")[idx]
    b = np.r_[z.real, z.imag].astype(np.float32)
    return idx, b


def pair(shape=SHAPE, seed=1):
    rng = np.random.default_rng(seed)
    x = (rng.uniform(-.2, 1.2, size=int(np.prod(shape)))).astype(np.float32)
    w = (LAM * rng.normal(size=(*shape, 3))).astype(np.float32)
    return x, w


def dense_F(shape, idx):
    n = int(np.prod(shape))
    phi = np.exp(-2j * np.pi * np.outer(idx, np.arange(n)) / n) / np.sqrt(n)
    return np.vstack([phi.real, phi.imag])


def numpy_D(z, shape):
    v = z.reshape(shape)
    g = np.zeros((*shape, 3))
    g[:-1, :, :, 0] = v[1:] - v[:-1]
    g[:, :-1, :, 1] = v[:, 1:] - v[:, :-1]
    g[:, :, :-1, 2] = v[:, :, 1:] - v[:, :, :-1]
    return g.reshape(-1)


def dense_D(shape):
    n = int(np.prod(shape))
    return np.stack([numpy_D(e, shape) for e in np.eye(n)], axis=1)


def general_definition(shape, idx, b, x, w, a1=1.0, a2=1.0, gamma=1.0, norms=None):
    """make_pair_residual_components on the (rescaled) family's blocks.

    Dense F and D are test scaffolding: the evaluator sees only products.
    ``norms`` are the family's block norms (``StreamingImaging.operator_norms``,
    power estimates from products since 2026-12-08), passed to the general
    definition as its ``block_norms``.
    The smooth block's dual is its gradient at s_1, as the general path's
    dual repair sets it; the TV dual is gamma/alpha_2 times w.
    """
    F = jnp.asarray(a1 * dense_F(shape, idx))
    Dm = jnp.asarray(a2 * dense_D(shape))
    Ks = [F, Dm]
    m1, m2 = F.shape[0], Dm.shape[0]
    K = jnp.concatenate(Ks, axis=0)
    slices = ((0, m1), (m1, m1 + m2))

    def adjoint_with_scale(y):
        total = jnp.zeros(K.shape[1])
        scale = jnp.asarray(0.0)
        for Ki, (s, e) in zip(Ks, slices):
            value = Ki.T @ y[s:e]
            total += value
            scale = jnp.maximum(scale, jnp.linalg.norm(value))
        return total, scale

    blocks = [SumSquares().scaled(gamma / a1 ** 2), GroupL2(gamma * LAM / a2, group_size=3)]
    evaluate = make_pair_residual_components(lambda v: K @ v, lambda y: K.T @ y, NonNeg(),
                                             blocks, slices, adjoint_with_scale=adjoint_with_scale,
                                             block_norms=(a1 * norms["data"], a2 * norms["tv"]))
    x64 = jnp.asarray(x, jnp.float64)
    l = jnp.concatenate([-a1 * jnp.asarray(b, jnp.float64), jnp.zeros(m2)])
    s1 = F @ x64 + l[:m1]
    y = jnp.concatenate([(gamma / a1 ** 2) * s1, (gamma / a2) * jnp.asarray(w, jnp.float64).reshape(-1)])
    out = evaluate(x64, y, (l, jnp.zeros(K.shape[1])))
    return float(out["r_primal"]), float(out["r_dual"])


def family(slab_bytes=1 << 20, **kwargs):
    idx, b = data()
    return StreamingImaging(SHAPE, idx, b, lam=LAM, slab_bytes=slab_bytes, **kwargs), idx, b


def test_residuals_are_the_general_path_definition_for_these_blocks():
    fam, idx, b = family(slab_bytes=192)        # one plane per slab: four slabs
    assert fam.ns == 4
    x, w = pair()
    report = fam.residual_report((x, None, None, w))
    with jax.enable_x64():
        e_p, e_d = general_definition(SHAPE, idx, b, x, w, norms=fam.operator_norms)
    assert report["accuracy_criterion"] == "relative_residuals" and report["finite"]
    assert report["relative_primal_residual"] == pytest.approx(e_p, rel=1e-9)
    assert report["relative_dual_residual"] == pytest.approx(e_d, rel=1e-9)
    assert report["relative_primal_residual"] > 1e-3 and report["relative_dual_residual"] > 1e-3


# Powers of two keep the scaled reference blocks exact in their float32 parameters.
@pytest.mark.parametrize("seed", [2, 4], ids=["zero_pair", "exact_pair"])
@pytest.mark.parametrize("a1,a2,gamma", [(4.0, 2.0 ** -7, 64.0), (0.25, 8.0, 2.0 ** -5), (1.0, 1.0, 1024.0)])
def test_relative_residuals_do_not_change_under_rescaling(a1, a2, gamma, seed):
    fam, idx, b = family(slab_bytes=384)        # two planes per slab
    x, w = pair(seed=seed)
    base = fam.residual_report((x, None, None, w))
    scaled = fam.residual_report((x, None, None, w), data_scale=a1, tv_scale=a2,
                                 objective_scale=gamma)
    with jax.enable_x64():
        e_p, e_d = general_definition(SHAPE, idx, b, x, w, a1, a2, gamma, norms=fam.operator_norms)
    for key, reference in (("relative_primal_residual", e_p), ("relative_dual_residual", e_d)):
        assert np.isfinite(base[key])
        assert scaled[key] == pytest.approx(base[key], rel=1e-9)
        assert scaled[key] == pytest.approx(reference, rel=1e-9)
    assert base["relative_primal_residual"] > 1e-3
    # At seed 2 the zero pair is the smaller, and its dual residual is 0.
    assert (base["relative_dual_residual"] == 0) if seed == 2 else (base["relative_dual_residual"] > 1e-3)
    # t_2' = (alpha_2^2 / gamma) t_2; the primal block keeps alpha_p = 1: t_g' = t_g / gamma.
    assert scaled["tv_step"] == pytest.approx(a2 ** 2 / gamma * base["tv_step"], rel=1e-9)
    assert scaled["primal_block_step"] == pytest.approx(base["primal_block_step"] / gamma, rel=1e-9)


def test_the_slab_width_does_not_change_the_residuals():
    x, w = pair(seed=3)
    reports = []
    for slab_bytes in (192, 384, 1 << 20):
        fam, _idx, _b = family(slab_bytes=slab_bytes)
        reports.append((fam.ns, fam.residual_report((x, None, None, w))))
    assert [ns for ns, _ in reports] == [4, 2, 1]
    for _ns, report in reports[1:]:
        for key in ("relative_primal_residual", "relative_dual_residual", "objective", "tv"):
            assert report[key] == pytest.approx(reports[0][1][key], rel=1e-12)


def test_the_data_dual_is_recovered_and_the_objective_is_reported():
    fam, idx, b = family()
    x, w = pair(seed=4)
    report = fam.residual_report((x, None, np.zeros_like(b), w))
    other = fam.residual_report((x, None, np.full_like(b, 7.0), w))
    assert other["relative_dual_residual"] == report["relative_dual_residual"]
    objective = fam.objective(x)
    assert report["data_fit"] == pytest.approx(objective["data_fit"], rel=1e-9)
    assert report["tv"] == pytest.approx(objective["tv"], rel=1e-9)
    assert report["min_x"] == pytest.approx(float(x.min())) and not report["feasible"]


def test_the_default_and_the_certified_gap_by_name():
    assert imaging_streamed.DEFAULT_ACCURACY == "relative_residuals"
    fam, _idx, _b = family()
    assert fam.accuracy == "relative_residuals" and fam.tol == 1e-3
    gap, _idx, _b = family(accuracy="objective_gap")
    assert gap.accuracy == "objective_gap"
    for bad in ("residual", "gate", 3):
        with pytest.raises(ValueError, match="accuracy"):
            family(accuracy=bad)


# ---------------------------------------------------------------- solves on the CPU
CUBE = (8, 8, 8)


def cube_data(seed=0):
    rng = np.random.default_rng(seed)
    n = int(np.prod(CUBE))
    idx = np.sort(rng.choice(np.arange(1, n), int(.4 * n), replace=False))
    phantom = np.zeros(CUBE, np.float32)
    phantom[1:5, 2:6, 2:7] = 1.0
    phantom[3:7, 1:4, 3:8] += .5
    z = np.fft.fft(phantom.reshape(-1).astype(np.float64), norm="ortho")[idx]
    return idx, np.r_[z.real, z.imag].astype(np.float32)


def test_operator_only_variant_accepts_on_the_residuals_at_its_checks():
    from ocs.solver.imaging_hybrid_oponly import OperatorOnlyHybrid
    idx, b = cube_data()
    # At 1e-3 this small instance already passes at the PDHG parent (e ~ 8e-4);
    # 1e-5 makes the ADMM phase and its checks run.
    tol = 1e-5
    fam = OperatorOnlyHybrid(CUBE, idx, b, slab_bytes=8 * 8 * 3 * 4 * 2, cg_limit=4096, tol=tol)
    assert fam.accuracy == "relative_residuals" and fam.ns == 4
    checks = []
    result = fam.solve(max_updates=150, seconds=900,
                       observer=lambda it, cand, dual, rep: checks.append((it, dual, rep)))
    assert result.accuracy_criterion == "relative_residuals"
    assert result.y is None and result.dual_source == "iterate"
    assert np.isnan(result.objective_gap) and np.isnan(result.objective_lower_bound)
    report = result.assessment
    assert result.status == ("solved" if report["accepts"] else "inaccurate")
    assert not checks[0][2]["accepts"] and len(checks) >= 2
    # The checks ran at the variant's schedule: the parent, then 10, 30, 70, 150.
    expected = [-3100, 10, 30, 70, 150]
    assert [it for it, _d, _r in checks] == expected[:len(checks)]
    assert all(d is None and r["accuracy_criterion"] == "relative_residuals" for _i, d, r in checks)
    assert [h["iterations"] for h in result.gap_history] == [0, 10, 30, 70, 150][:len(result.gap_history)]
    if report["accepts"]:
        assert report["relative_primal_residual"] <= tol and report["relative_dual_residual"] <= tol
    else:
        assert result.iters == 150
    # The returned pair gives the reported values.
    again = fam.residual_report((result.x, None, result.y_iterate[0], result.y_iterate[1]))
    assert again["relative_primal_residual"] == report["relative_primal_residual"]
    assert again["relative_dual_residual"] == report["relative_dual_residual"]


def test_the_certified_gap_stays_selectable_on_the_variant():
    from ocs.solver.imaging_hybrid_oponly import OperatorOnlyHybrid
    idx, b = cube_data()
    fam = OperatorOnlyHybrid(CUBE, idx, b, cg_limit=4096, accuracy="objective_gap", tol=1e-5)
    result = fam.solve(max_updates=30, seconds=900)
    assert result.accuracy_criterion == "objective_gap"
    report = result.assessment
    assert "certificate" in report and "gap" in report
    assert [h["iterations"] for h in result.gap_history] == [0, 10, 30][:len(result.gap_history)]
    assert len(result.gap_history) >= 2
    assert result.status == ("solved" if report["accepts"] else "inaccurate")
    assert result.objective_gap == report["gap"]


def test_streaming_pdhg_checks_the_residuals_on_its_schedule():
    idx, b = cube_data(seed=1)
    fam = StreamingImaging(CUBE, idx, b, lam=.02)
    result = fam.solve(max_updates=300, seconds=900)
    assert result.accuracy_criterion == "relative_residuals"
    assert [h["iterations"] for h in result.gap_history] == [0, 100, 300][:len(result.gap_history)]
    first = result.gap_history[0]
    # The zero start: x = 0 cannot meet the criterion. The pair at the minimizers
    # has dual residual 0 and primal ratio ||b|| / ||b|| = 1 on the data block.
    assert first["relative_primal_residual"] == pytest.approx(1.0) and not first["accepts"]


def test_the_norms_are_power_estimates_from_products():
    """The step norm and the block norms against dense SVDs (reference side only)."""
    fam, idx, _b = family(slab_bytes=192)
    F = dense_F(SHAPE, idx)
    Dm = dense_D(SHAPE)
    top = float(np.linalg.norm(np.vstack([F, Dm]), 2))
    f_top, d_top = float(np.linalg.norm(F, 2)), float(np.linalg.norm(Dm, 2))
    norms = fam.operator_norms
    assert norms["stacked_iters"] >= 100 and norms["block_iters"] == 20
    # power estimates are lower bounds, float32 rounding aside
    assert 0.99 * top <= norms["stacked"] <= top * (1 + 1e-5), (norms["stacked"], top)
    assert 0.999 * f_top <= norms["data"] <= f_top * (1 + 1e-5), (norms["data"], f_top)
    assert 0.9 * d_top <= norms["tv"] <= d_top * (1 + 1e-5), (norms["tv"], d_top)
    assert fam.tau * fam.sigma * top ** 2 < 1.0
    # the slab width does not change the estimates beyond rounding
    other, _i, _b2 = family(slab_bytes=1 << 20)
    for key in ("stacked", "data", "tv"):
        assert other.operator_norms[key] == pytest.approx(norms[key], rel=1e-5)
