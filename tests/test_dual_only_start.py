"""The dual-only start and the reordered primal-block residual (family 6 patch,
release_20261106, from mcf_scale_20261030/tree_wedge and tree_wedge2).

``solve_instance(warm_start=(None, y0))`` starts from the zero primal point and
``y0``.  On a single-instance solver the zero start is formed inside the program,
so the call holds no primal-sized input, and the iterates are those of
``(zeros, y0)``.  The primal block's exact pair is evaluated with its dual
formed twice, so no primal-sized product is held across its prox; the values
are those of ``_exact_pair``.

The solves use dense and elementwise operators only, whose products have one
summation order on the CPU, so the comparisons of whole solves are exact.  The
pair comparison allows single-precision rounding, since the two evaluations
are different programs.  The memory tests compile only.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ocs
from ocs.prox.library import CappedSimplex, L1, LogUtility, NonNeg

RELAXED = dict(pdhg_variant="relaxed", adaptive_omega=True, equilibrate="scalar")


def _f32(a):
    return jnp.asarray(a, jnp.float32)


# Nonsmooth primal blocks, the ones the reordered branch serves (a smooth primal block takes
# its gradient branch instead).  The guarantee is that the reformed evaluation returns the
# exact pair up to single-precision rounding: the two programs are the same arithmetic in a
# different order, and XLA fuses them differently, so the entries differ by a few units in
# the last place on the GPU (at most 1.6e-6 absolute in the release check).
@pytest.mark.parametrize("name", ["capped", "nonneg", "l1", "log"])
@pytest.mark.parametrize("seed", [0, 1])
def test_reformed_pair_is_the_exact_pair(name, seed):
    from ocs.solver.stopping import _exact_pair, _exact_pair_reformed
    rng = np.random.default_rng(seed)
    n, m = 12, 7
    K = _f32(rng.normal(size=(m, n)))
    c = _f32(rng.normal(size=n))
    y = _f32(rng.normal(size=m))
    x = _f32(np.abs(rng.normal(size=n)))
    block = {"capped": CappedSimplex(np.full(3, 1.5, np.float32), 4), "nonneg": NonNeg(),
             "l1": L1(0.3), "log": LogUtility(_f32(rng.uniform(0.5, 2, n)))}[name]

    def dual_of(v):
        return -(K.T @ v + c)

    for scale, dual_scale in ((jnp.linalg.norm(x), jnp.float32(2.5)),
                              (jnp.float32(0.0), jnp.float32(1.0)),
                              (jnp.linalg.norm(x), jnp.float32(0.0))):
        plain = jax.jit(lambda x, y, s, d: _exact_pair(block, x, dual_of(y), s, d))(
            x, y, scale, dual_scale)
        reformed = jax.jit(lambda x, y, s, d: _exact_pair_reformed(block, x, dual_of, y, s, d))(
            x, y, scale, dual_scale)
        for a, b in zip(plain, reformed):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)


def _flow(n=6, seed=1):
    """A small weighted-log flow (test_relaxed_single_instance.py), with an
    elementwise traffic map so the products have one summation order."""
    arcs = [(i, (i + 1) % n) for i in range(n)] + [((i + 1) % n, i) for i in range(n)]
    arcs += [(0, 3), (3, 0), (1, 4), (4, 1)]
    tail = np.array([a for a, _ in arcs]); head = np.array([b for _, b in arcs])
    rng = np.random.default_rng(seed)
    caps = rng.uniform(0.5, 2.0, len(arcs)).astype(np.float32)
    w = rng.uniform(0.5, 2.0, (n, n)).astype(np.float32)
    m = len(arcs)
    S = np.zeros((n, m), np.float32); S[tail, np.arange(m)] += 1; S[head, np.arange(m)] -= 1
    T = np.kron(S, np.eye(n, dtype=np.float32))
    off = [j * n + i for j in range(n) for i in range(n) if i != j]
    wv = np.asarray(w.T.reshape(-1)[off], np.float32)
    x = ocs.Variable(m * n)
    Tm = jnp.asarray(T[off])
    K = ocs.LinearOperator.from_forward(lambda v: jnp.sum(Tm * v[None, :], axis=1),
                                        n=m * n, m=len(off))
    prob = ocs.minimize([ocs.capped_simplex(x, caps, n), ocs.log_utility(K @ x, wv)])
    return prob, m * n, len(off)


def _identical(a, b):
    assert a.status == b.status
    assert a.iters == b.iters
    np.testing.assert_array_equal(np.asarray(a.x), np.asarray(b.x))
    np.testing.assert_array_equal(np.asarray(a.y), np.asarray(b.y))
    np.testing.assert_array_equal(np.asarray(a.residual), np.asarray(b.residual))


@pytest.mark.parametrize("layout", ["dense", "compact"])
def test_dual_only_start_is_the_zero_primal_start_relres(layout):
    prob, n, m = _flow()
    c = prob.compile(tol=1e-4, max_blocks=2000, data_layout=layout,
                     accuracy="relative_residuals", **RELAXED)
    assert c._single_dual_start_solver is not None
    y0 = jnp.full(m, -1.0, jnp.float32)
    dual_only = c.solve_instance({}, (None, y0))
    both = c.solve_instance({}, (jnp.zeros(n, jnp.float32), y0))
    assert both.status == "solved" and both.accuracy_criterion == "relative_residuals"
    _identical(dual_only, both)
    assert not y0.is_deleted()
    np.testing.assert_array_equal(np.asarray(y0), -np.ones(m, np.float32))
    # The domain test passes at the returned point: every traffic entry is positive.
    assert np.isfinite(float(c.certificate(dual_only.x, dual_only.y, {})["r_primal"]))


def test_dual_only_start_is_the_zero_primal_start_gap():
    prob, n, m = _flow()
    c = prob.compile(tol=1e-3, max_blocks=2000, dual_routes=[], accuracy="objective_gap",
                     **RELAXED)
    y0 = jnp.full(m, -1.0, jnp.float32)
    dual_only = c.solve_instance({}, (None, y0))
    both = c.solve_instance({}, (jnp.zeros(n, jnp.float32), y0))
    assert dual_only.accuracy_criterion == "objective_gap"
    _identical(dual_only, both)
    assert dual_only.objective_gap == both.objective_gap


def test_dual_only_start_on_the_batched_path():
    # The halpern variant has no single-instance solver: the zero start is formed
    # outside the program and the batched path runs it.
    prob, n, m = _flow()
    c = prob.compile(tol=1e-3, max_blocks=400, accuracy="relative_residuals",
                     pdhg_variant="halpern")
    assert c._single_solver is None
    y0 = jnp.full(m, -1.0, jnp.float32)
    _identical(c.solve_instance({}, (None, y0)),
               c.solve_instance({}, (jnp.zeros(n, jnp.float32), y0)))


def _bytes(fn, *args):
    ma = fn.lower_with_operands(*args).compile().memory_analysis()
    return ma.argument_size_in_bytes, ma.temp_size_in_bytes


def test_dual_only_program_takes_no_primal_input():
    # Compile only: the dual-only program's arguments are one primal array smaller.
    prob, n, m = _flow(n=12, seed=2)
    c = prob.compile(tol=1e-3, accuracy="relative_residuals", operator_norm="power",
                     dual_routes=[], **RELAXED)
    d = c._resolve({})
    y0 = jnp.full(m, -1.0, jnp.float32)
    args_dual, _ = _bytes(c._single_dual_start_solver, d, y0)
    args_both, _ = _bytes(c._single_solver, d, jnp.zeros(n, jnp.float32), y0)
    assert args_both - args_dual == 4 * n, (args_both, args_dual)
