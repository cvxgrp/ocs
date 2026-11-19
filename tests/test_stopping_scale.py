"""The scales of the criterion e-stop-res: the relative floor and the pair at the minimizers.

With the former scales Y_i = ||y_i|| and D = max_i ||K_i^T ybar_i||, every problem
in ``test_correct_points_are_accepted`` reached the iteration limit with status
inaccurate at a correct point.
"""
import jax.numpy as jnp
import numpy as np
import pytest

import ocs
from ocs.model.compile import CGCompiledFamily, CompiledFamily
from ocs.prox.library import L1, SumSquares
from ocs.solver.stopping import make_pair_residual_components

M, N = 60, 20


def _f32(a):
    return jnp.asarray(a, jnp.float32)


def _data():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, N))
    positive = 1.0 + rng.random(N)
    noisy = A @ positive + 0.1 * rng.standard_normal(M)
    return A, positive, noisy


def _nonneg_ls(x, A, b):
    return [ocs.nonneg(x), ocs.least_squares(ocs.Dense(_f32(A)) @ x - b)]


def _inactive(x, A, b):
    return [ocs.least_squares(ocs.Dense(_f32(A)) @ x - b),
            ocs.nonneg(ocs.Identity(N) @ x - ocs.Parameter("c"))]


def _solve(terms, data, **kwargs):
    return ocs.minimize(terms).compile(tol=1e-3, **kwargs).solve_instance(data)


@pytest.mark.parametrize("make", [_nonneg_ls, _inactive], ids=["interior", "inactive"])
def test_correct_points_are_accepted(make):
    A, _, b = _data()
    x, p = ocs.Variable(N), ocs.Parameter("b")
    data = {"b": _f32(b), "c": _f32(0.5 * np.ones(N))}
    sol = _solve(make(x, A, p), data)
    reference = np.linalg.lstsq(A, b, rcond=None)[0]
    assert sol.status == "solved"
    assert np.linalg.norm(np.asarray(sol.x) - reference) / np.linalg.norm(reference) < 1e-3


def test_a_lone_l1_block_is_accepted():
    A, _, b = _data()
    x, p = ocs.Variable(N), ocs.Parameter("b")
    sol = _solve([ocs.l1(ocs.Dense(_f32(A)) @ x - p, 1.0)], {"b": _f32(b)})
    assert sol.status == "solved"


def test_lone_logistic_accepted_when_a_minimizer_exists_and_not_otherwise():
    rng = np.random.default_rng(11)
    A = rng.standard_normal((400, N))
    truth = rng.standard_normal(N)
    mixed = np.where(A @ truth + 3.0 * rng.standard_normal(400) > 0, 1.0, -1.0)
    separable = np.where(A @ truth > 0, 1.0, -1.0)
    solved = _solve([ocs.logistic(ocs.Dense(_f32(-mixed[:, None] * A)) @ ocs.Variable(N))], {})
    assert solved.status == "solved"
    none = _solve([ocs.logistic(ocs.Dense(_f32(-separable[:, None] * A)) @ ocs.Variable(N))], {},
                  max_blocks=20)
    assert none.status != "solved"


@pytest.mark.parametrize("multiplier", [1.0, 100.0, 1e-3])
def test_his_multiply_a_and_b_test_on_equations(multiplier):
    rng = np.random.default_rng(1)
    A = multiplier * rng.standard_normal((20, 60))
    b = A @ rng.standard_normal(60)
    x, p = ocs.Variable(60), ocs.Parameter("b")
    sol = _solve([ocs.equality(ocs.Dense(_f32(A)) @ x - p)], {"b": _f32(b)})
    assert sol.status == "solved"
    assert np.linalg.norm(A @ np.asarray(sol.x) - b) <= 1e-3 * 1.01 * np.linalg.norm(b)


def test_inconsistent_equations_are_not_solved():
    rng = np.random.default_rng(2)
    A, b = rng.standard_normal((60, 20)), rng.standard_normal(60)
    x, p = ocs.Variable(20), ocs.Parameter("b")
    sol = _solve([ocs.equality(ocs.Dense(_f32(A)) @ x - p)], {"b": _f32(b)}, max_blocks=20)
    assert sol.status != "solved"


@pytest.mark.parametrize("gamma,alpha", [(100.0, 1.0), (1.0, 100.0), (1e-3, 1.0), (4.0, 7.0)])
def test_the_ratios_do_not_change_when_blocks_and_the_objective_are_rescaled(gamma, alpha):
    rng = np.random.default_rng(3)
    K1, b1 = rng.standard_normal((30, 12)), rng.standard_normal(30)
    K2, b2 = rng.standard_normal((25, 12)), rng.standard_normal(25)
    lam, root = 0.3, float(np.sqrt(gamma))

    def compiled(g, a):
        x, p1, p2 = ocs.Variable(12), ocs.Parameter("b1"), ocs.Parameter("b2")
        return ocs.minimize([ocs.nonneg(x), ocs.l1(ocs.Dense(_f32(a * K2)) @ x - p2, g * lam / a),
                             ocs.least_squares(ocs.Dense(_f32(float(np.sqrt(g)) * K1)) @ x - p1)
                             ]).compile(tol=1e-3)

    x0 = np.abs(rng.standard_normal(12)).astype(np.float32)
    y0 = rng.standard_normal(55).astype(np.float32)
    base = compiled(1.0, 1.0).certificate(_f32(x0), _f32(y0), {"b1": _f32(b1), "b2": _f32(b2)})
    y_scaled = np.concatenate([(gamma / alpha) * y0[:25], root * y0[25:]])
    other = compiled(gamma, alpha).certificate(_f32(x0), _f32(y_scaled),
                                               {"b1": _f32(root * b1), "b2": _f32(alpha * b2)})
    assert float(other["r_primal"]) == pytest.approx(float(base["r_primal"]), rel=1e-3)
    assert float(other["r_dual"]) == pytest.approx(float(base["r_dual"]), rel=1e-3)


def test_a_rounding_sized_dual_does_not_count_as_a_polar_violation():
    # Multiplying every block by 100 is the same problem. The inactive dual is then
    # rounding noise of both signs, which the guard measured against its own size.
    A, _, b = _data()
    reference = np.linalg.lstsq(A, b, rcond=None)[0]
    x, p, c = ocs.Variable(N), ocs.Parameter("b"), ocs.Parameter("c")
    terms = [ocs.least_squares(ocs.Dense(_f32(100.0 * A)) @ x - p),
             ocs.nonneg(ocs.Dense(_f32(100.0 * np.eye(N))) @ x - c)]
    sol = _solve(terms, {"b": _f32(100.0 * b), "c": _f32(50.0 * np.ones(N))})
    assert sol.status == "solved"
    assert np.linalg.norm(np.asarray(sol.x) - reference) / np.linalg.norm(reference) < 1e-3


def test_the_floor_leaves_the_term_scales_where_it_is_not_active():
    rng = np.random.default_rng(4)
    K1, K2 = _f32(rng.standard_normal((30, 40))), _f32(rng.standard_normal((25, 40)))
    matvec = lambda x: jnp.concatenate([K1 @ x, K2 @ x])
    rmatvec = lambda y: K1.T @ y[:30] + K2.T @ y[30:]
    spans = ((0, 30), (30, 55))
    norms = tuple(float(np.linalg.norm(np.asarray(K), 2)) for K in (K1, K2))
    x, y = _f32(rng.standard_normal(40)), _f32(rng.standard_normal(55))
    data = (_f32(rng.standard_normal(55)), _f32(0.1 * rng.standard_normal(40)))
    make = lambda **kw: make_pair_residual_components(matvec, rmatvec, None, (L1(1.0), SumSquares()),
                                                      spans, **kw)(x, y, data)
    former, floored = make(), make(block_norms=norms)
    assert float(floored["r_primal"]) == pytest.approx(float(former["r_primal"]), rel=1e-6)
    assert float(floored["r_dual"]) == pytest.approx(float(former["r_dual"]), rel=1e-6)


def test_the_floor_holds_the_dual_scale_where_a_single_term_forms_the_residual():
    # One block: D = ||K^T ybar|| alone gives the ratio 1 unless the residual is exactly zero.
    A, _, b = _data()
    K = _f32(A)
    reference = np.linalg.lstsq(A, b, rcond=None)[0]
    data = (_f32(-b), jnp.zeros(N, jnp.float32))
    norm = float(np.linalg.norm(A, 2))
    components = make_pair_residual_components(lambda x: K @ x, lambda y: K.T @ y, None,
                                               (SumSquares(),), ((0, M),), block_norms=(norm,))
    x = _f32(reference)
    report = components(x, K @ x - _f32(b), data)
    assert max(float(report["r_primal"]), float(report["r_dual"])) < 1e-3
    far = components(x + 0.1, K @ (x + 0.1) - _f32(b), data)
    assert max(float(far["r_primal"]), float(far["r_dual"])) > 1e-3


@pytest.mark.parametrize("multiplier", [1.0, 100.0, 1e-3])
@pytest.mark.parametrize("method", [None, "pdhg"], ids=["default", "pdhg"])
def test_his_multiply_a_and_b_test_never_accepts_zero(multiplier, method):
    A, _, b = _data()
    reference = np.linalg.lstsq(A, b, rcond=None)[0]
    x, p = ocs.Variable(N), ocs.Parameter("b")
    sol = _solve([ocs.least_squares(ocs.Dense(_f32(multiplier * A)) @ x - p)],
                 {"b": _f32(multiplier * b)}, method=method)
    error = np.linalg.norm(np.asarray(sol.x) - reference) / np.linalg.norm(reference)
    assert error < 1e-3, (sol.status, sol.iters, error)
    if method is None or multiplier >= 1.0:
        assert sol.status == "solved"


def _lone():
    A, positive, b = _data()
    x, p = ocs.Variable(N), ocs.Parameter("b")
    return A, positive, b, ocs.minimize([ocs.least_squares(ocs.Dense(_f32(A)) @ x - p)])


def test_a_lone_least_squares_block_goes_to_cgls_and_returns_the_exact_pair():
    A, _, b, problem = _lone()
    compiled = problem.compile(tol=1e-3)
    assert isinstance(compiled, CGCompiledFamily)
    sol = compiled.solve_instance({"b": _f32(b)})
    reference = np.linalg.lstsq(A, b, rcond=None)[0]
    assert sol.status == "solved" and sol.accuracy_criterion == "relative_residuals"
    assert sol.iters < 100
    assert np.linalg.norm(np.asarray(sol.x) - reference) / np.linalg.norm(reference) < 1e-4
    assert np.allclose(np.asarray(sol.y), A @ np.asarray(sol.x) - b, atol=1e-4)
    report = compiled.certificate(sol.x, data={"b": _f32(b)})
    assert max(report["r_primal"], report["r_dual"]) <= 1e-3


@pytest.mark.parametrize("multiplier", [1.0, 100.0, 1e-3])
def test_consistent_least_squares_is_accepted_on_the_right_hand_side(multiplier):
    A, positive, _, _ = _lone()
    A = multiplier * A
    b = A @ positive
    x, p = ocs.Variable(N), ocs.Parameter("b")
    sol = _solve([ocs.least_squares(ocs.Dense(_f32(A)) @ x - p)], {"b": _f32(b)})
    assert sol.status == "solved"
    assert np.linalg.norm(A @ np.asarray(sol.x) - b) <= 1e-3 * 1.01 * np.linalg.norm(b)


def test_an_ill_conditioned_gradient_that_grows_is_not_divergence():
    seed = np.random.default_rng(5)
    U, _ = np.linalg.qr(seed.standard_normal((60, 20)))
    V, _ = np.linalg.qr(seed.standard_normal((20, 20)))
    A = U @ np.diag(np.logspace(0, -2, 20)) @ V.T
    b = A @ seed.standard_normal(20) + 0.1 * seed.standard_normal(60)
    x, p = ocs.Variable(20), ocs.Parameter("b")
    sol = _solve([ocs.least_squares(ocs.Dense(_f32(A)) @ x - p)], {"b": _f32(b)})
    reference = np.linalg.lstsq(A, b, rcond=None)[0]
    optimal = 0.5 * np.sum((A @ reference - b) ** 2)
    assert sol.status == "solved"
    assert 0.5 * np.sum((A @ np.asarray(sol.x) - b) ** 2) <= (1 + 1e-4) * optimal


def test_a_primal_dual_option_keeps_the_primal_dual_path():
    _, _, b, problem = _lone()
    assert isinstance(problem.compile(tol=1e-3, method="pdhg"), CompiledFamily)
    assert isinstance(problem.compile(tol=1e-3, equilibrate="scalar"), CompiledFamily)
    assert isinstance(problem.compile(tol=1e-3, accuracy="objective_gap"), CompiledFamily)


def test_the_objective_gap_on_cgls_stays_unverified_without_a_ridge():
    _, _, b, problem = _lone()
    sol = problem.compile(tol=1e-3, method="cg", accuracy="objective_gap").solve_instance(
        {"b": _f32(b)})
    assert sol.status == "unverified" and sol.y is None
