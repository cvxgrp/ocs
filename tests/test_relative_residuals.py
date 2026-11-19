"""accuracy="relative_residuals": the residuals of one exact subgradient pair.

Boyd's description: one proximal evaluation per block gives a pair (zbar, ybar)
with ybar in df(zbar) exactly; the primal residual is K x + b - zbar and the
dual residual is K^T ybar with the SAME ybar; stop when both are small,
relative.  The pair is built from the returned (x, y) and the data alone, at
the step t_i = P_i / Y_i, so the residuals do not depend on the algorithm and
do not change when the blocks and the objective are rescaled.
"""
import jax.numpy as jnp
import numpy as np
import pytest

import ocs
from ocs.prox.library import L1, NonNeg, SumSquares
from ocs.solver.stopping import _exact_pair, make_pair_residual_components


def _evaluator(Ks, blocks, g_block=None):
    # Dense matrices are test scaffolding only: the evaluator sees products.
    sizes = [K.shape[0] for K in Ks]
    ends = np.cumsum(sizes)
    slices = tuple((int(e - s), int(e)) for s, e in zip(sizes, ends))
    stacked = jnp.concatenate(Ks, axis=0)

    def adjoint_with_scale(y):
        total = jnp.zeros(stacked.shape[1], y.dtype)
        scale = jnp.asarray(0.0, y.dtype)
        for K, (a, b) in zip(Ks, slices):
            value = K.T @ y[a:b]
            total += value
            scale = jnp.maximum(scale, jnp.linalg.norm(value))
        return total, scale

    return make_pair_residual_components(
        lambda x: stacked @ x, lambda y: stacked.T @ y, g_block, blocks, slices,
        adjoint_with_scale=adjoint_with_scale)


def _f32(a):
    return jnp.asarray(a, jnp.float32)


@pytest.mark.parametrize("block", [L1(0.7), NonNeg()])
def test_one_prox_gives_an_exact_subgradient_pair(block):
    rng = np.random.default_rng(0)
    s, y = _f32(rng.normal(size=50)), _f32(rng.normal(size=50))
    _err, zbar, ybar = _exact_pair(block, s, y, jnp.linalg.norm(s), jnp.linalg.norm(y))
    zbar, ybar = np.asarray(zbar), np.asarray(ybar)
    if isinstance(block, L1):
        on = np.abs(zbar) > 1e-6
        np.testing.assert_allclose(ybar[on], 0.7 * np.sign(zbar[on]), atol=1e-5)
        assert np.all(np.abs(ybar[~on]) <= 0.7 + 1e-5)
    else:
        assert np.all(zbar >= 0) and np.all(ybar <= 1e-6)
        assert np.max(np.abs(zbar * ybar)) <= 1e-5


@pytest.mark.parametrize("primal_block", [None, NonNeg()])
def test_relative_residuals_do_not_change_under_rescaling(primal_block):
    rng = np.random.default_rng(1)
    n, lam = 6, 0.8
    K1, K2 = _f32(rng.normal(size=(5, n))), _f32(rng.normal(size=(4, n)))
    l1, l2, c = _f32(rng.normal(size=5)), _f32(rng.normal(size=4)), _f32(rng.normal(size=n))
    x, y1, y2 = _f32(rng.normal(size=n)), _f32(rng.normal(size=5)), _f32(rng.normal(size=4))
    base = _evaluator([K1, K2], [L1(lam), NonNeg()], primal_block)(
        x, jnp.concatenate([y1, y2]), (jnp.concatenate([l1, l2]), c))
    # f_i'(u) = gamma f_i(u / alpha_i): lam' = gamma lam / alpha_1, and the
    # indicator is unchanged.  The primal block keeps alpha = 1.
    a1, a2, gamma = 3.0, 0.01, 50.0
    scaled = _evaluator([a1 * K1, a2 * K2], [L1(gamma * lam / a1), NonNeg()], primal_block)(
        x, jnp.concatenate([(gamma / a1) * y1, (gamma / a2) * y2]),
        (jnp.concatenate([a1 * l1, a2 * l2]), gamma * c))
    for key in ("r_primal", "r_dual"):
        assert np.isfinite(float(base[key])) and float(base[key]) > 1e-3
        assert float(scaled[key]) == pytest.approx(float(base[key]), rel=1e-4)


def test_an_optimal_pair_has_zero_relative_residuals():
    # minimize ||x - a||_1 + 1/2 ||x||^2, optimum x = clip(a, -1, 1), with
    # y_2 = grad = x and y_1 = -x, so K^T y = y_1 + y_2 = 0.
    a = _f32([2.5, -0.4, 0.3, -3.0, 0.9])
    x = jnp.clip(a, -1.0, 1.0)
    eye = jnp.eye(5, dtype=jnp.float32)
    out = _evaluator([eye, eye], [L1(1.0), SumSquares()])(
        x, jnp.concatenate([-x, x]), (jnp.concatenate([-a, jnp.zeros(5)]), jnp.zeros(5)))
    assert float(out["r_primal"]) <= 1e-6
    assert float(out["r_dual"]) <= 1e-6


def test_the_dual_residual_uses_the_corrected_subgradient():
    # A dual far from the graph: the returned y does not sum to zero after
    # correction, so the dual residual of the pair is not that of y itself.
    eye = jnp.eye(3, dtype=jnp.float32)
    a = _f32([1.0, 2.0, 3.0])
    x = _f32([0.0, 0.0, 0.0])
    y = jnp.concatenate([_f32([5.0, -5.0, 5.0]), -_f32([5.0, -5.0, 5.0])])
    out = _evaluator([eye, eye], [L1(1.0), L1(1.0)])(
        x, y, (jnp.concatenate([-a, jnp.zeros(3)]), jnp.zeros(3)))
    # K^T y = 0 for the returned dual, yet the corrected pair is not balanced.
    assert float(out["r_dual"]) > 1e-2


def _family():
    weights = jnp.array([1.0, 2.0, 3.0])
    K = ocs.LinearOperator.from_forward(lambda v: weights * v, n=3, m=3)
    x = ocs.Variable(3)
    b = ocs.Parameter("b")
    return ocs.minimize([ocs.nonneg(x), ocs.least_squares(K @ x - b)])


DATA = {"b": jnp.array([-1.0, 2.0, 3.0])}


@pytest.mark.parametrize("options", [{}, {"pdhg_variant": "relaxed", "adaptive_omega": True,
                                          "equilibrate": "scalar"}])
def test_solve_accepts_on_the_relative_residuals(options):
    comp = _family().compile(tol=1e-4, accuracy="relative_residuals", **options)
    s = comp.solve_instance(DATA)
    assert s.status == "solved"
    assert s.accuracy_criterion == "relative_residuals"
    assert s.residual <= 1e-4
    np.testing.assert_allclose(np.asarray(s.x), [0, 1, 1], atol=2e-3)


def test_batch_rows_carry_the_same_criterion():
    comp = _family().compile(tol=1e-4, accuracy="relative_residuals")
    rows = comp.solve_many_results({"b": jnp.array([[-1.0, 2.0, 3.0], [2.0, -2.0, 6.0]])})
    for row, expected in zip(rows, ([0, 1, 1], [2, 0, 2])):
        assert row.status == "solved"
        assert row.accuracy_criterion == "relative_residuals"
        np.testing.assert_allclose(np.asarray(row.x), expected, atol=2e-3)


def test_the_criterion_is_chosen_at_compile():
    gap = _family().compile(tol=1e-4, accuracy="objective_gap")
    with pytest.raises(ValueError, match="relative_residuals"):
        gap.solve_instance(DATA, accuracy="relative_residuals")
    pair = _family().compile(tol=1e-4, accuracy="relative_residuals")
    with pytest.raises(ValueError, match="relative_residuals"):
        pair.solve_instance(DATA, accuracy="objective_gap")
    with pytest.raises(ValueError, match="relative_residuals"):
        _family().compile(tol=1e-4, accuracy="relative_residuals", residual_norm="data")


def test_the_default_criterion_is_the_relative_residuals():
    s = _family().compile(tol=1e-3).solve_instance(DATA)
    assert s.status == "solved"
    assert s.accuracy_criterion == "relative_residuals"
    # The historical norms have no residual pair, so they keep the gap.
    assert _family().compile(tol=1e-3, residual_norm="data")._accuracy == "objective_gap"
    gap = _family().compile(tol=1e-3, accuracy="objective_gap")
    assert gap.solve_instance(DATA).accuracy_criterion == "objective_gap"
    assert gap.solve_instance(DATA, accuracy="residual").accuracy_criterion == "fixed_point"
