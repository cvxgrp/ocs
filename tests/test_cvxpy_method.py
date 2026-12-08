"""The solve method ``problem.solve(method="OCS")`` on stock CVXPY.

Importing ``ocs.cvxpy_mf`` registers the method through CVXPY's public
``Problem.register_solve``, and no CVXPY file is changed.  These tests check
that the method never reaches CVXPY's matrix stuffing, that it writes back
what ``problem.solve()`` writes back, and that its answers agree with the
reference solvers CVXPY ships with.
Run: python -m pytest tests/test_cvxpy_method.py
"""
import numpy as np
import pytest

cp = pytest.importorskip("cvxpy")
try:
    import ocs.cvxpy_mf  # noqa: F401  (registers the method)
    from ocs.cvxpy_mf.solve import _cone_lower  # noqa: F401
    _HAVE_SOLVE = True
except Exception:
    _HAVE_SOLVE = False

pytestmark = pytest.mark.skipif(not _HAVE_SOLVE, reason="needs newer cvxpy reduction APIs")

OPTS = dict(tol=1e-4)


def _rel(a, b):
    return abs(a - b) / (1 + abs(b))


def _forbid_stuffing(monkeypatch):
    """Make every route to a stuffed matrix raise: CVXPY's own solve path,
    the matrix-stuffing reductions, and the matrix constructor of cvxcore.
    Call it after any reference solve in the test."""
    import cvxpy.cvxcore.python.canonInterface as ci
    from cvxpy.reductions.matrix_stuffing import MatrixStuffing
    from cvxpy.reductions.dcp2cone.cone_matrix_stuffing import ConeMatrixStuffing

    def boom(*args, **kwargs):
        raise AssertionError("CVXPY was asked to form a matrix")
    for owner, name in ((ci, "get_problem_matrix"), (MatrixStuffing, "apply"),
                        (ConeMatrixStuffing, "apply"), (cp.Problem, "_solve")):
        monkeypatch.setattr(owner, name, boom)


@pytest.fixture
def no_stuffing(monkeypatch):
    _forbid_stuffing(monkeypatch)


def test_method_is_registered():
    assert cp.Problem.REGISTERED_SOLVE_METHODS.get("OCS") is ocs.cvxpy_mf.solve_method


def test_lasso_matches_reference_without_stuffing(monkeypatch):
    rng = np.random.default_rng(2)
    m, n = 30, 18
    A = rng.normal(size=(m, n))
    b = A @ (rng.random(n) < 0.2) + 0.01 * rng.normal(size=m)
    x = cp.Variable(n)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ x - b) + 0.1 * cp.norm1(x)))
    ref = prob.solve(solver="CLARABEL")
    x_ref = np.array(x.value)
    _forbid_stuffing(monkeypatch)
    val = prob.solve(method="OCS", **OPTS)
    assert prob.status == cp.OPTIMAL
    assert val == prob.value
    assert _rel(val, ref) < 1e-2
    assert np.linalg.norm(x.value - x_ref) < 5e-2 * (1 + np.linalg.norm(x_ref))
    assert prob.solver_stats.solver_name == "OCS"
    assert prob.solver_stats.num_iters > 0
    assert prob.solution.attr["ocs_accuracy_criterion"]
    assert prob.solution.attr["ocs_operator_parameters_evaluated"] is False


def test_lp_value_and_duals_match_reference(monkeypatch):
    rng = np.random.default_rng(3)
    m, n = 12, 20
    A = rng.random((m, n)) + 0.1
    b = rng.random(m) + 1.0
    c = rng.random(n) + 0.5
    x = cp.Variable(n)
    cover = A @ x >= b
    prob = cp.Problem(cp.Minimize(c @ x), [cover, x >= 0])
    ref = prob.solve(solver="CLARABEL")
    y_ref = np.array(cover.dual_value)
    _forbid_stuffing(monkeypatch)
    val = prob.solve(method="OCS", **OPTS)
    assert prob.status == cp.OPTIMAL
    assert _rel(val, ref) < 1e-2
    assert np.all(x.value >= -1e-3)
    y = np.array(cover.dual_value)
    assert np.linalg.norm(y - y_ref) < 5e-2 * (1 + np.linalg.norm(y_ref))

def test_maximize_and_second_order_cone(no_stuffing):
    rng = np.random.default_rng(5)
    n = 6
    a = rng.normal(size=n)
    x = cp.Variable(n)
    prob = cp.Problem(cp.Maximize(-cp.sum(x)), [cp.norm2(x - a) <= 1])
    val = prob.solve(method="OCS", **OPTS)
    # The point closest to -inf in each coordinate on the unit ball around a.
    x_star = a - np.ones(n) / np.sqrt(n)
    assert prob.status == cp.OPTIMAL
    assert _rel(val, -x_star.sum()) < 1e-2
    assert np.linalg.norm(x.value - x_star) < 5e-2


def test_parameter_change_reuses_the_compiled_family(monkeypatch):
    """Solving again after a parameter changes value reuses the compiled
    family, and gives the point a fresh compile gives (default tolerance)."""
    from ocs.ir import ProblemFamily
    calls = []
    compile_ = ProblemFamily.compile

    def counting(self, *args, **kwargs):
        calls.append(1)
        return compile_(self, *args, **kwargs)
    monkeypatch.setattr(ProblemFamily, "compile", counting)

    rng = np.random.default_rng(7)
    m, n = 25, 15
    A = rng.normal(size=(m, n))
    bp = cp.Parameter(m)
    x = cp.Variable(n)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ x - bp)), [x >= 0])
    for value in (A @ rng.random(n), A @ rng.normal(size=n)):
        bp.value = value
        val = prob.solve(method="OCS")
        assert prob.status == cp.OPTIMAL
        x_reused = np.array(x.value)
        fresh_b = cp.Parameter(m, value=value)
        fresh = cp.Problem(cp.Minimize(cp.sum_squares(A @ x - fresh_b)), [x >= 0])
        fresh_val = fresh.solve(method="OCS")
        assert np.allclose(x_reused, x.value, rtol=1e-6, atol=1e-6)
        assert _rel(val, fresh_val) < 1e-6
        ref = cp.Problem(cp.Minimize(cp.sum_squares(A @ x - value)), [x >= 0]).solve(
            solver="CLARABEL")
        assert _rel(val, ref) < 1e-2, (val, ref)
    assert len(calls) == 3          # prob once, each fresh problem once
    # Different compile keywords compile again.
    prob.solve(method="OCS", tol=1e-2)
    assert len(calls) == 4


def test_parameter_times_variable_is_evaluated_each_solve(monkeypatch):
    from ocs.ir import ProblemFamily
    calls = []
    compile_ = ProblemFamily.compile

    def counting(self, *args, **kwargs):
        calls.append(1)
        return compile_(self, *args, **kwargs)
    monkeypatch.setattr(ProblemFamily, "compile", counting)

    P = cp.Parameter((2, 2))
    x = cp.Variable(2)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(P @ x - np.ones(2)) + 0.1 * cp.sum_squares(x)),
                      [x >= 0])
    points = []
    for value in (np.eye(2), 2.0 * np.eye(2)):
        P.value = value
        ref = prob.solve(solver="SCS", eps=1e-9)
        val = prob.solve(method="OCS", **OPTS)
        assert _rel(val, ref) < 1e-3, (val, ref)
        assert prob.solution.attr["ocs_operator_parameters_evaluated"] is True
        points.append(np.array(x.value))
    assert not np.allclose(points[0], points[1])   # the operator was rebuilt
    assert len(calls) == 2


def test_unconstrained_linear_objective_is_unbounded(no_stuffing):
    x = cp.Variable(3)
    prob = cp.Problem(cp.Minimize(cp.sum(x)))
    val = prob.solve(method="OCS")
    assert prob.status == cp.UNBOUNDED
    assert val == -np.inf
    assert x.value is None


def test_solver_keyword_must_not_name_another_solver():
    x = cp.Variable(2)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(x)))
    with pytest.raises(ValueError, match="cannot be combined"):
        prob.solve(method="OCS", solver="SCS")


def test_unsupported_problem_raises_solver_error():
    """Stock CVXPY canonicalizes a perspective through an auxiliary stuffed
    problem, so the method refuses it rather than form a matrix."""
    from ocs.cvxpy_mf.solve import _supports_symbolic_perspective
    if _supports_symbolic_perspective():
        pytest.skip("this CVXPY canonicalizes the perspective symbolically")
    x = cp.Variable()
    t = cp.Variable(nonneg=True)
    prob = cp.Problem(cp.Minimize(cp.perspective(cp.square(x), t)), [x >= 1, t <= 2])
    with pytest.raises(cp.error.SolverError, match="perspective"):
        prob.solve(method="OCS")
