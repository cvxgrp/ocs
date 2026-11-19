"""Transport interface, accuracy="relative_residuals" (criterion e-stop-res).

The residuals of a returned (plan, potentials) pair are those the general path
defines for the problem's blocks: one equality block on the marginal operator
and the nonnegative quadratic as the primal block.  They are checked here
against ``make_pair_residual_components`` itself and against a compiled
general family, for invariance under the paper's rescaling, for equality of
the streamed (row-block) and resident evaluations, and on the transport
recurrence.  The session tests need an NVIDIA GPU and skip elsewhere.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ocs
from ocs.ir import Term
from ocs.prox.library import Equality, NonNeg
from ocs.solver.stopping import make_pair_residual_components
from ocs.transport import PreparedQuadraticOT, QuadraticOTResult
from ocs.transport import _prepared
from ocs.transport._residuals import (BlockedResiduals, CRITERIA, check_accuracy,
                                      device_report, relative_residuals)


def instance(n=7, seed=0, spread=1.0):
    rng = np.random.default_rng(seed)
    cost = rng.uniform(size=(n, n)).astype(np.float32)
    p = rng.uniform(.5, 1.5, size=n).astype(np.float32)
    p /= p.sum()
    q = rng.uniform(.5, 1.5, size=n).astype(np.float32)
    q /= q.sum()
    # A pair away from the optimum, with negative plan entries and potentials
    # of both signs, so that every branch of both proxes is exercised.
    plan = (np.outer(p, q) + spread * .02 * rng.normal(size=(n, n)) / n).astype(np.float32)
    u = rng.normal(size=n).astype(np.float32)
    v = rng.normal(size=n).astype(np.float32)
    return cost, p, q, plan, u, v


def general_definition(cost, p, q, plan, u, v, reg):
    """make_pair_residual_components on the same blocks; the dense marginal
    matrix is test scaffolding: the evaluator sees only its products."""
    n = p.size
    rows = np.kron(np.eye(n), np.ones((1, n)))
    cols = np.kron(np.ones((1, n)), np.eye(n))
    K = jnp.asarray(np.vstack([rows, cols]), jnp.float64)

    def adjoint_with_scale(y):
        value = K.T @ y
        return value, jnp.linalg.norm(value)

    evaluate = make_pair_residual_components(
        lambda x: K @ x, lambda y: K.T @ y, NonNeg().with_linear_quadratic(e=float(reg)),
        [Equality()], [(0, 2 * n)], adjoint_with_scale=adjoint_with_scale,
        block_norms=(float(np.sqrt(2.0 * n)),))
    x = jnp.asarray(plan.reshape(-1), jnp.float64)
    y = -jnp.concatenate([jnp.asarray(u, jnp.float64), jnp.asarray(v, jnp.float64)])
    l = -jnp.concatenate([jnp.asarray(p, jnp.float64), jnp.asarray(q, jnp.float64)])
    out = evaluate(x, y, (l, jnp.asarray(cost.reshape(-1), jnp.float64)))
    return float(out["r_primal"]), float(out["r_dual"])


# Dyadic parameters: the general path stores the quadratic coefficient in float32.
@pytest.mark.parametrize("seed,reg", [(0, .75), (1, 2.0 ** -7), (2, 32.0)])
def test_residuals_are_the_general_path_definition_for_these_blocks(seed, reg):
    data = instance(seed=seed)
    report = relative_residuals(*data, reg)
    with jax.enable_x64():
        e_p, e_d = general_definition(*data, reg)
    assert report["accuracy_criterion"] == "relative_residuals"
    assert report["finite"] and np.isfinite(e_p) and np.isfinite(e_d)
    assert report["relative_primal_residual"] == pytest.approx(e_p, rel=1e-10)
    assert report["relative_dual_residual"] == pytest.approx(e_d, rel=1e-10)


def test_residuals_match_a_compiled_general_family():
    n, reg = 6, .5
    cost, p, q, plan, u, v = instance(n=n, seed=3)
    x = ocs.Variable(n * n)
    family = ocs.minimize(
        [Term(ocs.Identity(n * n), ocs.NonNeg().with_linear_quadratic(e=reg)),
         ocs.equality(ocs.MarginalOperator(n, n) @ x - ocs.Parameter("m"))],
        cost=ocs.Parameter("c"))
    comp = family.compile(tol=1e-3, accuracy="relative_residuals")
    data = {"m": jnp.asarray(np.concatenate([p, q])), "c": jnp.asarray(cost.reshape(-1))}
    out = comp.certificate(jnp.asarray(plan.reshape(-1)), -jnp.asarray(np.concatenate([u, v])), data)
    # The compiled family evaluates in float32 and adds its separate domain
    # guards to r_primal/r_dual; the pair residuals themselves are these.
    e_p = float(out.get("r_fixedpoint_primal", out["r_primal"]))
    e_d = float(out.get("r_fixedpoint_dual", out["r_dual"]))
    report = relative_residuals(cost, p, q, plan, u, v, reg)
    assert report["relative_primal_residual"] == pytest.approx(e_p, rel=2e-4)
    assert report["relative_dual_residual"] == pytest.approx(e_d, rel=2e-4)


@pytest.mark.parametrize("alpha,gamma", [(3.0, 50.0), (0.01, 0.02), (40.0, 1.0)])
def test_relative_residuals_do_not_change_under_rescaling(alpha, gamma):
    # K_1' = alpha K_1, b_1' = alpha b_1, f' = gamma f(./alpha), the primal
    # block g' = gamma g (alpha_p = 1): cost gamma C, regularization gamma reg,
    # and the dual (and so the returned potentials) scaled by gamma / alpha.
    reg = .7
    cost, p, q, plan, u, v = instance(seed=4)
    base = relative_residuals(cost, p, q, plan, u, v, reg)
    scaled = relative_residuals(gamma * cost.astype(np.float64), p, q, plan,
                                (gamma / alpha) * u.astype(np.float64),
                                (gamma / alpha) * v.astype(np.float64), gamma * reg,
                                marginal_scale=alpha)
    for key in ("relative_primal_residual", "relative_dual_residual"):
        assert np.isfinite(base[key]) and base[key] > 1e-3
        assert scaled[key] == pytest.approx(base[key], rel=1e-9)
    # The steps transform as the paragraph says: t_i' = (alpha_i^2 / gamma) t_i.
    assert scaled["marginal_step"] == pytest.approx(alpha ** 2 / gamma * base["marginal_step"], rel=1e-9)
    assert scaled["plan_step"] == pytest.approx(base["plan_step"] / gamma, rel=1e-9)


@pytest.mark.parametrize("rows", [1, 3, 4, 9])
def test_streamed_row_blocks_match_the_resident_evaluation(rows):
    reg = .7
    cost, p, q, plan, u, v = instance(n=9, seed=5)
    resident = relative_residuals(cost, p, q, plan, u, v, reg)
    calls = []

    def sweep(fn):
        calls.append(0)
        for i0 in range(0, 9, rows):
            fn(np.int32(i0), jnp.asarray(plan[i0:i0 + rows]), jnp.asarray(cost[i0:i0 + rows]))

    with jax.enable_x64():
        streamed = BlockedResiduals().evaluate(sweep, jnp.asarray(p), jnp.asarray(q),
                                               -u.astype(np.float64), -v.astype(np.float64),
                                               np.float64(reg))
    assert len(calls) == 2                      # two passes over the row blocks
    for key in ("relative_primal_residual", "relative_dual_residual",
                "marginal_block_residual", "primal_block_residual", "plan_step"):
        assert streamed[key] == pytest.approx(resident[key], rel=1e-12)
    assert streamed["residual_pass"] == resident["residual_pass"]


def test_an_exactly_optimal_pair_has_zero_residuals():
    # Constant cost and uniform marginals: X = 1/n^2 and u_i + v_j = -(c + reg/n^2)
    # in the minimization sign, so the returned potentials are (c + reg/n^2)/2.
    n, c0, reg = 4, .25, 1.0
    cost = np.full((n, n), c0, np.float32)
    p = np.full(n, 1 / n, np.float32)
    plan = np.full((n, n), 1 / n ** 2, np.float32)
    pot = np.full(n, (c0 + reg / n ** 2) / 2, np.float32)
    report = relative_residuals(cost, p, p, plan, pot, pot, reg)
    assert report["residual_pass"]
    assert report["relative_primal_residual"] <= 1e-7
    assert report["relative_dual_residual"] <= 1e-7


def test_the_recurrence_meets_the_criterion_at_a_100_update_check():
    # The interface's own recurrence (XLA execution on the CPU) and the check
    # the session runs every 100 updates, with the iterate's (x, y).
    from ocs.transport._first_order import centered_initial_state, make_segment
    n, reg = 12, .7
    cost, p, q, _plan, _u, _v = instance(n=n, seed=6)
    cost /= cost.max()
    segment = make_segment(True, "xla", False)
    state = centered_initial_state(jnp.asarray(cost), jnp.asarray(p), jnp.asarray(q), np.float32(reg))
    history = []
    for check in range(1, 201):
        state = segment(state, jnp.asarray(cost), jnp.asarray(p), jnp.asarray(q),
                        np.float32(reg), jnp.int32(100))
        report = device_report(jnp.asarray(cost), jnp.asarray(p), jnp.asarray(q),
                               state[0], state[1], state[2], reg)
        history.append(max(report["relative_primal_residual"], report["relative_dual_residual"]))
        if report["residual_pass"]:
            break
    assert report["residual_pass"], history[-5:]
    # The returned arrays (potentials negated) give the same values.
    again = relative_residuals(cost, p, q, np.asarray(state[0]), -np.asarray(state[1]),
                               -np.asarray(state[2]), reg)
    assert again["relative_primal_residual"] == pytest.approx(report["relative_primal_residual"], rel=1e-12)
    assert again["relative_dual_residual"] == pytest.approx(report["relative_dual_residual"], rel=1e-12)
    assert history[0] > history[-1]


def test_the_default_and_the_former_test_by_name():
    assert _prepared.DEFAULT_ACCURACY == "relative_residuals"
    assert CRITERIA == ("relative_residuals", "marginal_bracket")
    assert check_accuracy(None, _prepared.DEFAULT_ACCURACY) == "relative_residuals"
    assert check_accuracy("marginal_bracket", _prepared.DEFAULT_ACCURACY) == "marginal_bracket"
    for bad in ("objective_gap", "gate", 1, True):
        with pytest.raises(ValueError, match="accuracy"):
            PreparedQuadraticOT(4, regularization=1, accuracy=bad)


def test_the_streamed_variant_checks_its_option_before_the_gpu():
    from ocs.transport._stream import StreamedQuadraticOT, StreamedOTResult
    with pytest.raises(ValueError, match="accuracy"):
        StreamedQuadraticOT(64, regularization=1.0, accuracy="objective_gap")
    row = StreamedOTResult(None, None, None, {"accuracy_criterion": "relative_residuals",
                                              "residual_pass": True, "gate_pass": False}, {})
    assert row.solved and row.accuracy_criterion == "relative_residuals"


def test_results_name_the_criterion_that_decided_them():
    residual = QuadraticOTResult(None, None, None, {"accuracy_criterion": "relative_residuals",
                                                    "residual_pass": False, "gate_pass": True}, {})
    assert not residual.solved and residual.accuracy_criterion == "relative_residuals"
    bracket = QuadraticOTResult(None, None, None, {"gate_pass": True}, {})
    assert bracket.solved and bracket.accuracy_criterion == "marginal_bracket"


# ---------------------------------------------------------------- sessions (GPU)
@pytest.fixture
def gpu():
    pytest.importorskip("cupy")
    if jax.devices()[0].platform != "gpu":
        pytest.skip("NVIDIA GPU qualification")


def fixture(n=35):
    rng = np.random.RandomState(42)
    points = rng.normal(size=(2, n, 2)).astype(np.float32)
    c = np.sum((points[0, :, None, :] - points[1, None, :, :]) ** 2, axis=-1)
    c = np.ascontiguousarray(c / np.max(c), dtype=np.float32)
    p = np.full(n, 1 / n, np.float32)
    return c, p, p.copy()


def test_session_default_accepts_on_the_returned_pair(gpu):
    c, p, q = fixture()
    with PreparedQuadraticOT(35, regularization=.7, return_capacity=1) as session:
        assert session.accuracy == "relative_residuals"
        result = session.solve(c, p, q)
    assert result.solved and result.accuracy_criterion == "relative_residuals"
    assert result.statistics["accuracy_criterion"] == "relative_residuals"
    again = relative_residuals(c, p, q, result.plan, result.row_potential,
                               result.column_potential, np.float32(.7))
    for key in ("relative_primal_residual", "relative_dual_residual"):
        assert result.report[key] <= 1e-3
        assert again[key] == pytest.approx(result.report[key], rel=1e-12)
    assert result.statistics["iterations"] % 100 == 0


def test_session_keeps_the_marginal_bracket_by_name(gpu):
    from ocs.transport._assessment import assess
    c, p, q = fixture()
    with PreparedQuadraticOT(35, regularization=.7, return_capacity=1,
                             accuracy="marginal_bracket") as session:
        result = session.solve(c, p, q)
    assert result.solved and result.accuracy_criterion == "marginal_bracket"
    assert assess(c, p, q, result.plan, result.row_potential, result.column_potential,
                  np.float32(.7))["gate_pass"]


def test_batch_lanes_accept_on_their_own_pairs(gpu):
    rng = np.random.RandomState(512)
    values = dict(cost=rng.uniform(size=(3, 35, 35)).astype(np.float32),
                  p=np.full((3, 35), 1 / 35, np.float32), q=np.full((3, 35), 1 / 35, np.float32))
    with PreparedQuadraticOT(35, regularization=.7, batch_size=3, return_capacity=1) as s:
        rows = s.solve_many_results(values)
    for i, row in enumerate(rows):
        assert row.solved and row.accuracy_criterion == "relative_residuals"
        again = relative_residuals(values["cost"][i], values["p"][i], values["q"][i], row.plan,
                                   row.row_potential, row.column_potential, np.float32(.7))
        assert again["relative_dual_residual"] == pytest.approx(
            row.report["relative_dual_residual"], rel=1e-12)


def test_streamed_session_matches_the_resident_definition(gpu):
    from ocs.transport._stream import StreamedQuadraticOT
    c, p, q = fixture(64)
    session = StreamedQuadraticOT(64, regularization=.7, block_rows=32, return_capacity=1)
    result = session.solve(c, p, q)
    assert result.solved and result.accuracy_criterion == "relative_residuals"
    again = relative_residuals(c, p, q, result.plan, result.row_potential,
                               result.column_potential, np.float32(.7))
    for key in ("relative_primal_residual", "relative_dual_residual"):
        assert again[key] == pytest.approx(result.report[key], rel=1e-10)
