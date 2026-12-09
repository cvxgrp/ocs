"""The experimental kernels against the plain path, interpreted, so these tests
run on any device: the whole-iteration flow kernel follows the plain iterates,
and the BinPack kernels form the same products and solve."""
import functools

import numpy as np
import jax
import jax.numpy as jnp
import pytest

import ocs
from ocs.experimental import binpack_kernel, flow_step


def incidence(V, E, seed=0):
    r = np.random.default_rng(seed)
    N = np.zeros((V, E), np.float32)
    for a in range(E):
        tail, head = r.choice(V, 2, replace=False)
        N[tail, a], N[head, a] = 1.0, -1.0
    return N


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


SLOPES = np.float32([0.0, 1.0, 4.0])
INTERCEPTS = np.float32([0.0, -1.0, -7.0])


def flow_family(N, K, mu=9e-4, ridge=None):
    """The kernel's family, with the ridge (mu/2)||x||^2 written as the
    examples write it, an identity term with a scaled block."""
    V, E = N.shape
    n = E * K
    x = ocs.Variable(n)
    rhs = ocs.Parameter("rhs")
    if ridge is None:
        ridge = ocs.ir.Term(ocs.Identity(n), ocs.SumSquares().scaled(mu))
    return ocs.minimize([ocs.nonneg(x),
                         ridge,
                         ocs.equality(ocs.MultiCommodityFlow(N, K, execution="xla") @ x - rhs),
                         ocs.pwl(ocs.CommoditySum(E, K) @ x, SLOPES, INTERCEPTS)])


def flow_data(N, K, seed=5):
    F = np.random.default_rng(seed).uniform(0.0, 1.0, (N.shape[1], K)).astype(np.float32)
    return {"rhs": jnp.asarray((N @ F).reshape(-1))}


INTERPRET = functools.partial(flow_step, interpret=True)
OPTIONS = dict(block=50, equilibrate="sgd", pdhg_variant="standard", primal_weight=8.0,
               accuracy="relative_residuals")


@pytest.mark.parametrize("K", [1, 4, 7])
def test_the_flow_kernel_follows_the_plain_iterates(K):
    # A tolerance no iterate meets, so both runs take the whole budget.
    N = incidence(20, 60)
    data = flow_data(N, K)
    plain = flow_family(N, K).compile(max_blocks=6, tol=1e-9, **OPTIONS).solve_instance(data)
    fused = flow_family(N, K).compile(max_blocks=6, tol=1e-9, iteration_kernel=INTERPRET,
                                      **OPTIONS).solve_instance(data)
    assert int(fused.iters) == int(plain.iters) == 300
    assert rel(fused.x, plain.x) < 1e-3
    assert rel(fused.y, plain.y) < 1e-3


def test_the_flow_kernel_tiles_a_long_row():
    N = incidence(30, 40)
    K = 40
    data = flow_data(N, K)
    plain = flow_family(N, K).compile(max_blocks=4, tol=1e-9, **OPTIONS).solve_instance(data)
    fused = flow_family(N, K).compile(max_blocks=4, tol=1e-9, iteration_kernel=functools.partial(
        flow_step, interpret=True, max_tile=16), **OPTIONS).solve_instance(data)
    assert rel(fused.x, plain.x) < 1e-3
    assert rel(fused.y, plain.y) < 1e-3


def test_the_flow_kernel_solves_with_the_plain_status():
    N = incidence(20, 60)
    K = 4
    data = flow_data(N, K)
    plain = flow_family(N, K).compile(max_blocks=400, tol=1e-3, **OPTIONS).solve_instance(data)
    fused = flow_family(N, K).compile(max_blocks=400, tol=1e-3, iteration_kernel=INTERPRET,
                                      **OPTIONS).solve_instance(data)
    assert fused.status == plain.status == "solved"
    assert abs(int(fused.iters) - int(plain.iters)) <= 100
    assert rel(fused.x, plain.x) < 5e-2


@pytest.mark.parametrize("slopes,intercepts", [
    ([0.0, 1.0, 4.0], [0.0, -1.0, -7.0]),
    ([4.0, 0.0, 1.0], [-7.0, 0.0, -1.0]),                 # unsorted
    ([0.0, 1.0, 1.0, 4.0], [0.0, -3.0, -1.0, -7.0]),      # a repeated slope, the larger intercept wins
    ([0.0, 1.0, 2.0, 4.0], [0.0, -1.0, -5.0, -7.0]),      # a piece that is never active
    ([2.0], [3.0]),
])
def test_the_pwl_closed_form_matches_the_bisection(slopes, intercepts):
    from ocs.experimental.flow_step import pwl_conjugate_prox, pwl_envelope
    from ocs.prox.groups import _conjugate_prox
    from ocs.prox.library import PiecewiseLinearConvex
    block = PiecewiseLinearConvex(np.float32(slopes), np.float32(intercepts))
    r = np.random.default_rng(0)
    v = jnp.asarray(r.normal(1.0, 8.0, 4000), jnp.float32)
    s = jnp.asarray(10.0 ** r.uniform(-3, 2, 4000), jnp.float32)
    closed = pwl_conjugate_prox(*pwl_envelope(block), v, s)
    assert np.max(np.abs(np.asarray(closed - _conjugate_prox(block, v, s)))) < 2e-3
    assert float(jnp.min(closed)) >= min(slopes) and float(jnp.max(closed)) <= max(slopes)


def test_the_flow_kernel_refuses_another_form():
    N = incidence(20, 60)
    K = 2
    n = 60 * K
    x = ocs.Variable(n)
    prob = ocs.minimize([ocs.nonneg(x), ocs.equality(ocs.MultiCommodityFlow(N, K, execution="xla") @ x - ocs.Parameter("rhs")),
                         ocs.pwl(ocs.CommoditySum(60, K) @ x, SLOPES, INTERCEPTS)])
    with pytest.raises(ValueError, match="flow_step takes"):
        prob.compile(max_blocks=2, iteration_kernel=INTERPRET, **OPTIONS)


def test_the_flow_kernel_refuses_a_diagonal_ridge_and_names_the_identity_form():
    """The kernel reads nothing from the ridge's operator (2026-12-09): a ridge
    written through ocs.Diagonal is refused, never read entry by entry, and the
    error says how to write it."""
    N = incidence(20, 60)
    K = 2
    n = 60 * K
    x = ocs.Variable(n)
    diagonal = ocs.sum_squares(ocs.Diagonal(np.float32(0.03) * np.ones(n, np.float32)) @ x)
    prob = flow_family(N, K, ridge=diagonal)
    with pytest.raises(ValueError, match=r"flow_step takes the ridge as an identity term.*"
                                         r"ocs\.Identity\(n\), ocs\.SumSquares\(\)\.scaled\(mu\)"):
        prob.compile(max_blocks=2, iteration_kernel=INTERPRET, **OPTIONS)


@pytest.mark.parametrize("block", [ocs.SumSquares(), ocs.SumSquares().scaled(4e-2)])
def test_the_flow_kernel_takes_the_ridge_scale_from_the_block(block):
    """The scale of the ridge comes from its block alone: unscaled and scaled
    sums of squares both follow the plain iterates."""
    N = incidence(20, 60)
    K = 3
    data = flow_data(N, K)
    ridge = ocs.ir.Term(ocs.Identity(60 * K), block)
    plain = flow_family(N, K, ridge=ridge).compile(max_blocks=4, tol=1e-9, **OPTIONS).solve_instance(data)
    fused = flow_family(N, K, ridge=ridge).compile(max_blocks=4, tol=1e-9, iteration_kernel=INTERPRET,
                                                   **OPTIONS).solve_instance(data)
    assert rel(fused.x, plain.x) < 1e-3
    assert rel(fused.y, plain.y) < 1e-3


def test_the_flow_kernel_requires_standard_pdhg():
    N = incidence(20, 60)
    options = dict(OPTIONS, pdhg_variant="halpern")
    with pytest.raises(ValueError, match="iteration_kernel"):
        flow_family(N, 2).compile(max_blocks=2, iteration_kernel=INTERPRET, **options)


def binpack_pair(I=37, B=5, R=2, seed=0):
    r = np.random.default_rng(seed)
    Rmat = r.uniform(0.1, 1.0, (R, I)).astype(np.float32)
    return Rmat, B, jnp.asarray(r.standard_normal(I * B), jnp.float32), jnp.asarray(r.standard_normal(I + R * B), jnp.float32)


@pytest.mark.parametrize("entries", [64, 4096])
def test_binpack_kernel_products(entries):
    Rmat, B, x, y = binpack_pair()
    plain = ocs.BinPack(Rmat, B)
    op = binpack_kernel(ocs.BinPack(Rmat, B), interpret=True, entries=entries)
    assert type(op) is ocs.BinPack
    assert rel(op.matvec(x), plain.matvec(x)) < 1e-5
    assert rel(op.rmatvec(y), plain.rmatvec(y)) < 1e-5


def test_binpack_kernel_vmap():
    Rmat, B, x, _ = binpack_pair()
    plain = ocs.BinPack(Rmat, B)
    op = binpack_kernel(ocs.BinPack(Rmat, B), interpret=True)
    batch = jnp.stack([x, 2.0 * x])
    assert rel(jax.vmap(op.matvec)(batch), jax.vmap(plain.matvec)(batch)) < 1e-5
