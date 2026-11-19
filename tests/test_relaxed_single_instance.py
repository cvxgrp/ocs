"""The relaxed variant's single-instance residual path (memory, 2026-10-30).

``solve_instance`` on a relaxed family runs one batch-of-one program: the batched
solver's computation, with the batch axis added and removed inside the program and
the outer loop's predicate a scalar, so vmap neither evaluates the stopping residual
a second time to mask rows nor keeps the previous proximal pair live for the mask.  It must
return the batched path's pair, block count and residual exactly, leave a caller's
warm start valid and unchanged, and, on the weighted-log flow family, hold one
primal-sized array fewer.

The solves use dense and diagonal operators only: their products have a fixed
summation order, so the comparisons can be exact.  The memory test compiles only.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ocs
from ocs.ir import ProblemFamily, Term

RELAXED = dict(pdhg_variant="relaxed", adaptive_omega=True, equilibrate="scalar",
               accuracy="relative_residuals")


def build(layout, **options):
    opts = dict(block=7, max_blocks=50, tol=1e-4, data_layout=layout, **RELAXED)
    opts.update(options)
    return ProblemFamily(2, [Term(ocs.Identity(2), ocs.NonNeg()),
        Term(ocs.Dense(np.diag([2., 3.]).astype(np.float32)), ocs.SumSquares(), lambda d: d["offset"]),
        Term(ocs.Dense(np.eye(2, dtype=np.float32)), ocs.L1(.1))],
        cost_fn=lambda d: d["cost"]).compile(**opts)


def identical(a, b):
    assert a.status == b.status
    assert a.iters == b.iters
    assert a.x.shape == b.x.shape and a.y.shape == b.y.shape
    np.testing.assert_array_equal(np.asarray(a.x), np.asarray(b.x))
    np.testing.assert_array_equal(np.asarray(a.y), np.asarray(b.y))
    np.testing.assert_array_equal(np.asarray(a.residual), np.asarray(b.residual))


DATA = {"offset": jnp.asarray([-1., -2.]), "cost": jnp.asarray([.2, -.1])}


@pytest.mark.parametrize("layout", ["dense", "compact"])
def test_single_instance_is_the_batch_of_one_exactly(layout):
    c = build(layout)
    assert c._single_solver is not None and c._single_cold_solver is not None
    batched = jax.tree_util.tree_map(lambda a: a[None], DATA)
    cold = c.solve_instance(DATA)
    assert cold.status == "solved" and cold.accuracy_criterion == "relative_residuals"
    identical(cold, c.solve_many_results(batched)[0])
    warm = (jnp.asarray([.2, .3]), jnp.asarray([.1, -.1, .03, .02]))
    saved = [np.asarray(v).copy() for v in (*warm, cold.x, cold.y)]
    result = c.solve_instance(DATA, warm_start=warm)
    expected = c.solve_many_results(batched, warm_start=(warm[0][None], warm[1][None]))[0]
    identical(result, expected)
    # The caller's warm start (and an earlier result) still belong to the caller.
    for current, before in zip((*warm, cold.x, cold.y), saved):
        assert not current.is_deleted()
        np.testing.assert_array_equal(np.asarray(current), before)
    certificate = c.certificate(result.x, result.y, DATA)
    assert max(certificate["r_primal"], certificate["r_dual"]) == pytest.approx(
        result.residual, rel=5e-6, abs=5e-7)


@pytest.mark.parametrize("layout", ["dense", "compact"])
@pytest.mark.parametrize("budget", [0, 50])
@pytest.mark.parametrize("kind", ["data", "warm"])
def test_nonfinite_input_matches_the_batch(layout, budget, kind):
    c = build(layout, max_blocks=budget)
    data = dict(DATA)
    warm = (jnp.asarray([0., 0.]), jnp.zeros(4))
    if kind == "data":
        data["offset"] = jnp.asarray([jnp.nan, -2.])
    else:
        warm = (jnp.asarray([jnp.nan, 0.]), warm[1])
    result = c.solve_instance(data, warm_start=warm)
    expected = c.solve_many_results(jax.tree_util.tree_map(lambda a: a[None], data),
                                    warm_start=(warm[0][None], warm[1][None]))[0]
    identical(result, expected)
    assert result.status == "numerical_error" and result.iters == 0


def _flow():
    """The weighted-log flow of test_relaxed_anchor.py, solved from PDMCF's start
    (F = 0, Y = -1).  The traffic map is applied as an elementwise product and a row
    sum, not a matrix product: XLA picks a GEMM algorithm by timing at each compile,
    so two programs can sum a matrix product in different orders, while its
    reductions have one order."""
    arcs = [(i, (i + 1) % 6) for i in range(6)] + [((i + 1) % 6, i) for i in range(6)]
    arcs += [(0, 3), (3, 0), (1, 4), (4, 1)]
    tail = np.array([a for a, _ in arcs]); head = np.array([b for _, b in arcs])
    rng = np.random.default_rng(1)
    caps = rng.uniform(0.5, 2.0, len(arcs)).astype(np.float32)
    w = rng.uniform(0.5, 2.0, (6, 6)).astype(np.float32)
    n, m = 6, len(arcs)
    S = np.zeros((n, m), np.float32); S[tail, np.arange(m)] += 1; S[head, np.arange(m)] -= 1
    T = np.kron(S, np.eye(n, dtype=np.float32))         # vec(S G), G (m x n) row-major
    off = [j * n + i for j in range(n) for i in range(n) if i != j]
    wv = np.asarray(w.T.reshape(-1)[off], np.float32)
    x = ocs.Variable(m * n)
    Tm = jnp.asarray(T[off])
    K = ocs.LinearOperator.from_forward(lambda v: jnp.sum(Tm * v[None, :], axis=1),
                                        n=m * n, m=len(off))
    prob = ocs.minimize([ocs.capped_simplex(x, caps, n), ocs.log_utility(K @ x, wv)])
    return prob, m * n, len(off)


def test_weighted_log_flow_matches_the_batch():
    prob, n, m = _flow()
    c = prob.compile(tol=1e-4, max_blocks=2000, **RELAXED)
    warm = (jnp.zeros(n, jnp.float32), jnp.full(m, -1.0, jnp.float32))
    result = c.solve_instance({}, warm)
    assert result.status == "solved"
    assert all(not a.is_deleted() for a in warm)
    np.testing.assert_array_equal(np.asarray(warm[1]), -np.ones(m, np.float32))
    expected = c.solve_many_results({"_": jnp.zeros((1,))},
                                    warm_start=(warm[0][None], warm[1][None]))[0]
    identical(result, expected)
    identical(c.solve_instance({}), c.solve_many_results({"_": jnp.zeros((1,))})[0])


def _primal_units(fn, unit, *args):
    ma = fn.lower_with_operands(*args).compile().memory_analysis()
    return (ma.argument_size_in_bytes + ma.output_size_in_bytes - ma.alias_size_in_bytes
            + ma.temp_size_in_bytes) / unit


class _Traffic(ocs.LinearOperator):
    """x = vec(G), G (m x n): the traffic map of the flow harness (segment sums and row gathers)."""

    def __init__(self, n, m, tail, head):
        super().__init__((n * (n - 1), m * n))
        self.n, self.m = n, m
        self.tail, self.head = jnp.asarray(tail, jnp.int32), jnp.asarray(head, jnp.int32)

    def matvec(self, x):
        n, m = self.n, self.m
        G = x.reshape(m, n)
        P = (jax.ops.segment_sum(G, self.tail, num_segments=n)
             - jax.ops.segment_sum(G, self.head, num_segments=n))
        return P.reshape(-1)[1:].reshape(n - 1, n + 1)[:, :-1].reshape(-1)

    def rmatvec(self, v):
        n = self.n
        V = v.reshape(n - 1, n)
        Q = jnp.concatenate([jnp.zeros((1,), v.dtype),
                             jnp.concatenate([V, jnp.zeros((n - 1, 1), v.dtype)], 1).reshape(-1)]).reshape(n, n)
        return (Q[self.tail] - Q[self.head]).reshape(-1)


def test_single_instance_flow_program_holds_one_primal_array_fewer():
    # Compile only (no run, so the scatter's summation order does not matter): on the
    # weighted-log flow family the batch-of-one program no longer keeps the previous
    # proximal pair live across a block.  Measured here (V = 256): 7.28 against 8.03; at V = 1000 and 3000 (2026-10-30):
    # 5.79 against 6.70 primal-sized arrays (the batched program, which itself dropped
    # from 7.70 with the ordering barrier of the relaxed step).  The claim is made for
    # this family only; on other families the peak can sit elsewhere.
    n = 256
    arcs = [(i, (i + k) % n) for i in range(n) for k in (1, n - 1, 7, n - 7)]
    tail = np.array([a for a, _ in arcs]); head = np.array([b for _, b in arcs])
    m = len(arcs)
    caps = np.random.default_rng(0).uniform(0.5, 2.0, m).astype(np.float32)
    w = np.random.default_rng(1).uniform(0.5, 2.0, n * (n - 1)).astype(np.float32)
    x = ocs.Variable(m * n)
    K = _Traffic(n, m, tail, head)
    deg = np.bincount(tail, minlength=n) + np.bincount(head, minlength=n)
    K.norm_bound = float(np.sqrt(2.0 * deg.max()))
    c = ocs.minimize([ocs.capped_simplex(x, caps, n), ocs.log_utility(K @ x, w)]).compile(
        tol=1e-3, operator_norm="bound", dual_routes=[], **RELAXED)
    d = c._resolve({})
    db = jax.tree_util.tree_map(lambda a: a[None], d)
    unit = 4.0 * m * n
    single = _primal_units(c._single_cold_solver, unit, d)
    batched = _primal_units(c._cold_solver, unit, db)
    assert single <= batched - 0.5, (single, batched)
