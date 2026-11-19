"""MultiCommodityFlow through the nonzeros of N: the same products, derivatives,
and solves as the dense matrix product.  The kernel runs interpreted here, so
these tests run on any device."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

import ocs
from ocs._operands import operand_jit
from ocs.operators._sparse_rows import SparseRows, sparse_enough


def incidence(V, E, seed=0, one_ended=0):
    """A random node-arc incidence; the first ``one_ended`` arcs touch one node."""
    r = np.random.default_rng(seed)
    N = np.zeros((V, E), np.float32)
    for a in range(E):
        tail, head = r.choice(V, 2, replace=False)
        N[tail, a] = 1.0
        if a >= one_ended:
            N[head, a] = -1.0
    return N


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def pair(N, K, seed=1):
    r = np.random.default_rng(seed)
    V, E = N.shape
    return (jnp.asarray(r.standard_normal(E * K), jnp.float32),
            jnp.asarray(r.standard_normal(V * K), jnp.float32))


@pytest.mark.parametrize("execution", ["xla", "interpret"])
@pytest.mark.parametrize("K", [1, 3, 4, 7, 1500])
@pytest.mark.parametrize("one_ended", [0, 5])
def test_products_match_the_dense_operator(execution, K, one_ended):
    N = incidence(30, 80, one_ended=one_ended)
    sparse = ocs.MultiCommodityFlow(N, K, execution=execution)
    dense = ocs.MultiCommodityFlow(N, K, execution="dense")
    assert sparse._forward is not None and dense._forward is None
    x, y = pair(N, K)
    assert rel(sparse.matvec(x), dense.matvec(x)) < 1e-5
    assert rel(sparse.rmatvec(y), dense.rmatvec(y)) < 1e-5
    lhs = float(jnp.vdot(sparse.matvec(x), y))
    assert abs(lhs - float(jnp.vdot(x, sparse.rmatvec(y)))) <= 1e-3 * max(abs(lhs), 1.0)


@pytest.mark.parametrize("execution", ["xla", "interpret"])
def test_weighted_values_are_kept(execution):
    N = incidence(30, 80) * np.random.default_rng(2).uniform(0.5, 2.0, (1, 80)).astype(np.float32)
    sparse = ocs.MultiCommodityFlow(N, 3, execution=execution)
    dense = ocs.MultiCommodityFlow(N, 3, execution="dense")
    x, y = pair(N, 3)
    assert rel(sparse.matvec(x), dense.matvec(x)) < 1e-5
    assert rel(sparse.rmatvec(y), dense.rmatvec(y)) < 1e-5


def test_float64_products_are_exact_for_unit_values():
    N = incidence(30, 80)
    with jax.enable_x64():
        for execution in ("xla", "interpret"):
            op = ocs.MultiCommodityFlow(N, 3, execution=execution)
            r = np.random.default_rng(3)
            x = jnp.asarray(r.standard_normal(240), jnp.float64)
            y = jnp.asarray(r.standard_normal(90), jnp.float64)
            F = np.asarray(x).reshape(80, 3)
            Y = np.asarray(y).reshape(30, 3)
            assert op.matvec(x).dtype == jnp.float64
            assert np.allclose(op.matvec(x), (N.astype(np.float64) @ F).ravel(), rtol=1e-14, atol=1e-14)
            assert np.allclose(op.rmatvec(y), (N.astype(np.float64).T @ Y).ravel(), rtol=1e-14, atol=1e-14)


def test_a_dense_matrix_keeps_the_dense_product():
    N = np.random.default_rng(0).normal(size=(12, 40)).astype("f")
    op = ocs.MultiCommodityFlow(N, 4)
    assert op._forward is None and op.N.shape == (12, 40)
    assert not sparse_enough(N)


def test_a_nonfinite_matrix_keeps_the_dense_product():
    N = incidence(30, 80)
    N[0, 0] = np.nan
    assert ocs.MultiCommodityFlow(N, 2)._forward is None


def test_a_traced_matrix_keeps_the_dense_product():
    N = incidence(30, 80)
    x, _ = pair(N, 2)

    @jax.jit
    def through(M):
        return ocs.MultiCommodityFlow(M, 2).matvec(x)

    assert rel(through(jnp.asarray(N)), ocs.MultiCommodityFlow(N, 2, execution="dense").matvec(x)) < 1e-6


def test_auto_runs_on_this_device():
    N = incidence(30, 80)
    x, y = pair(N, 3)
    op = ocs.MultiCommodityFlow(N, 3)
    dense = ocs.MultiCommodityFlow(N, 3, execution="dense")
    assert op._forward is not None
    assert rel(op.matvec(x), dense.matvec(x)) < 1e-5
    assert rel(op.rmatvec(y), dense.rmatvec(y)) < 1e-5


@pytest.mark.parametrize("execution", ["auto", "xla"])
def test_derivatives_match_the_dense_operator(execution):
    N = incidence(30, 80)
    op = ocs.MultiCommodityFlow(N, 3, execution=execution)
    dense = ocs.MultiCommodityFlow(N, 3, execution="dense")
    x, y = pair(N, 3)
    primal, tangent = jax.jvp(op.matvec, (x,), (x,))
    assert rel(primal, dense.matvec(x)) < 1e-5 and rel(tangent, dense.matvec(x)) < 1e-5
    _, pullback = jax.vjp(op.matvec, x)
    assert rel(pullback(y)[0], dense.rmatvec(y)) < 1e-5
    grad = jax.grad(lambda z: jnp.sum(op.matvec(z) * y))(x)
    assert rel(grad, dense.rmatvec(y)) < 1e-5


def test_linear_transpose_of_the_xla_form():
    # jax.linear_transpose reads the program itself and has no rule for a kernel.
    N = incidence(30, 80)
    op = ocs.MultiCommodityFlow(N, 3, execution="xla")
    dense = ocs.MultiCommodityFlow(N, 3, execution="dense")
    x, y = pair(N, 3)
    assert rel(jax.linear_transpose(op.matvec, x)(y)[0], dense.rmatvec(y)) < 1e-5


@pytest.mark.parametrize("execution", ["auto", "xla", "interpret"])
def test_vmap_and_operand_jit(execution):
    N = incidence(30, 80)
    op = ocs.MultiCommodityFlow(N, 3, execution=execution)
    dense = ocs.MultiCommodityFlow(N, 3, execution="dense")
    x, _ = pair(N, 3)
    batch = jnp.stack([x, 2.0 * x, -x])
    out = jax.vmap(op.matvec)(batch)
    assert rel(out, jax.vmap(dense.matvec)(batch)) < 1e-5
    assert rel(operand_jit(op.matvec)(x), dense.matvec(x)) < 1e-5


def test_the_kernel_form_runs_through_xla_on_a_device_without_kernels():
    # An eager call with arrays on the CPU: the branch goes by their device, not the default device.
    N = incidence(30, 80)
    op = ocs.MultiCommodityFlow(N, 3, execution="pallas")
    dense = ocs.MultiCommodityFlow(N, 3, execution="dense")
    x, y = pair(N, 3)
    cpu = jax.devices("cpu")[0]
    assert rel(op.matvec(jax.device_put(x, cpu)), dense.matvec(x)) < 1e-5
    assert rel(op.rmatvec(jax.device_put(y, cpu)), dense.rmatvec(y)) < 1e-5
    assert rel(jax.jit(op.matvec)(jax.device_put(x, cpu)), dense.matvec(x)) < 1e-5


def test_sparse_rows_handles_an_empty_row():
    A = np.zeros((4, 6), np.float32)
    A[0, 1], A[3, 5] = 2.0, -1.0
    X = jnp.asarray(np.random.default_rng(0).standard_normal((6, 3)), jnp.float32)
    for execution in ("xla", "interpret"):
        assert rel(SparseRows(A, 3, execution)(X), A @ np.asarray(X)) < 1e-6


def _flow_problem(N, K, execution):
    V, E = N.shape
    n = E * K
    x = ocs.Variable(n)
    rhs = ocs.Parameter("rhs")
    prob = ocs.minimize([ocs.nonneg(x),
                         ocs.sum_squares(ocs.Diagonal(np.float32(0.03) * np.ones(n, np.float32)) @ x),
                         ocs.equality(ocs.MultiCommodityFlow(N, K, execution=execution) @ x - rhs),
                         ocs.pwl(ocs.CommoditySum(E, K) @ x, np.float32([0.0, 1.0, 4.0]),
                                 np.float32([0.0, -1.0, -7.0]))])
    return prob.compile(block=100, max_blocks=200, tol=1e-3, equilibrate="sgd", pdhg_variant="standard",
                        primal_weight=8.0, accuracy="relative_residuals")


@pytest.mark.parametrize("execution", ["xla", "interpret", "auto"])
def test_a_flow_solve_matches_the_dense_operator(execution):
    N = incidence(30, 80, seed=4)
    K = 4
    r = np.random.default_rng(5)
    F = r.uniform(0.0, 1.0, (80, K)).astype(np.float32)
    data = {"rhs": jnp.asarray((N @ F).reshape(-1))}
    base = _flow_problem(N, K, "dense").solve_instance(data)
    s = _flow_problem(N, K, execution).solve_instance(data)
    assert s.status == base.status == "solved"
    assert abs(int(s.iters) - int(base.iters)) <= 100
    assert rel(s.x, base.x) < 5e-2
