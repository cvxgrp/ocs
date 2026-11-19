"""The domain test of the relative residuals (family 6 patch, release_20261106).

From ``mcf_scale_20261030/patches/test_domain_guard.py`` (tree_relres_guard),
extended to the floor scales (``block_norms``), the primal block, and a scaled
block.  A block that declares ``in_domain`` (the log utility, whose domain is
the open positive orthant) has e_p set to +inf when its argument, s_i = K_i x +
b_i or x for the primal block, lies outside the domain.  The test can only
reject a pair: at a point inside every domain the residuals are exactly those
without it.
"""
import jax.numpy as jnp
import numpy as np
import pytest

from ocs.prox.base import _Scaled
from ocs.prox.library import CappedSimplex, LogUtility, NonNeg
from ocs.solver.stopping import make_pair_residual_components


def _f32(a):
    return jnp.asarray(a, jnp.float32)


def _evaluator(Ks, blocks, g_block=None, floor=False):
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

    norms = (tuple(float(np.linalg.norm(np.asarray(K), 2)) for K in Ks) if floor else None)
    return make_pair_residual_components(
        lambda x: stacked @ x, lambda y: stacked.T @ y, g_block, blocks, slices,
        adjoint_with_scale=adjoint_with_scale, block_norms=norms)


class _NoGuard(LogUtility):
    """The same block without its domain test, as before the patch."""
    in_domain = None


def test_log_utility_domain_test():
    block = LogUtility(_f32([1.0, 2.0, 0.5]))
    assert bool(block.in_domain(_f32([0.1, 2.0, 3.0])))
    assert not bool(block.in_domain(_f32([0.1, 0.0, 3.0])))
    assert not bool(block.in_domain(_f32([0.1, -1e-6, 3.0])))
    assert not bool(block.in_domain(_f32([0.1, jnp.nan, 3.0])))
    assert not bool(block.in_domain(_f32([0.1, jnp.inf, 3.0])))
    # value() reads the same test: +inf exactly outside the domain.
    assert float(block.value(_f32([0.1, 0.0, 3.0]))) == np.inf
    assert np.isfinite(float(block.value(_f32([0.1, 2.0, 3.0]))))


def _problem(seed):
    rng = np.random.default_rng(seed)
    n, m = 8, 6
    K = _f32(np.abs(rng.normal(size=(m, n))))
    w = _f32(rng.uniform(0.3, 3.0, size=m))
    y = _f32(-rng.uniform(0.5, 2.0, size=m))
    return K, w, y, rng


PRIMAL = {"nonneg": NonNeg, "capped": lambda: CappedSimplex(np.full(2, 3.0, np.float32), 4)}


@pytest.mark.parametrize("floor", [False, True])
@pytest.mark.parametrize("primal", sorted(PRIMAL))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_guard_rejects_a_point_outside_the_domain(seed, primal, floor):
    K, w, y, rng = _problem(seed)
    x = _f32(np.abs(rng.normal(size=K.shape[1])))
    # Shift one argument slightly below zero through the offset b.
    s = np.asarray(K @ x)
    b = np.zeros(K.shape[0], np.float32); b[0] = -s[0] - 1e-5
    data = (_f32(b), jnp.zeros(K.shape[1], jnp.float32))
    guarded = _evaluator([K], [LogUtility(w)], PRIMAL[primal](), floor)(x, y, data)
    unguarded = _evaluator([K], [_NoGuard(w)], PRIMAL[primal](), floor)(x, y, data)
    assert np.isfinite(float(unguarded["r_primal"]))
    assert float(guarded["r_primal"]) == np.inf
    np.testing.assert_array_equal(np.asarray(guarded["r_dual"]), np.asarray(unguarded["r_dual"]))


@pytest.mark.parametrize("floor", [False, True])
@pytest.mark.parametrize("primal", sorted(PRIMAL))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_guard_only_rejects(seed, primal, floor):
    # Inside the domain the test changes nothing: every reported field is identical.
    K, w, y, rng = _problem(seed)
    x = _f32(np.abs(rng.normal(size=K.shape[1])) + 0.1)
    data = (jnp.zeros(K.shape[0], jnp.float32), _f32(rng.normal(size=K.shape[1])))
    guarded = _evaluator([K], [LogUtility(w)], PRIMAL[primal](), floor)(x, y, data)
    unguarded = _evaluator([K], [_NoGuard(w)], PRIMAL[primal](), floor)(x, y, data)
    assert set(guarded) == set(unguarded)
    for key in guarded:
        np.testing.assert_array_equal(np.asarray(guarded[key]), np.asarray(unguarded[key]))


@pytest.mark.parametrize("floor", [False, True])
def test_scaled_block_keeps_the_test(floor):
    # dom(c f) = dom f for c > 0, so 2 log_utility rejects the same point.
    K, w, y, rng = _problem(3)
    x = _f32(np.abs(rng.normal(size=K.shape[1])))
    s = np.asarray(K @ x)
    b = np.zeros(K.shape[0], np.float32); b[2] = -s[2] - 1e-4
    data = (_f32(b), jnp.zeros(K.shape[1], jnp.float32))
    out = _evaluator([K], [_Scaled(LogUtility(w), 2.0)], NonNeg(), floor)(x, y, data)
    assert float(out["r_primal"]) == np.inf
    inside = (jnp.zeros(K.shape[0], jnp.float32), data[1])
    assert np.isfinite(float(_evaluator([K], [_Scaled(LogUtility(w), 2.0)], NonNeg(),
                                        floor)(x, y, inside)["r_primal"]))


@pytest.mark.parametrize("floor", [False, True])
def test_primal_block_domain_test(floor):
    # The log utility as the primal block: x itself must be positive.
    rng = np.random.default_rng(4)
    K = _f32(rng.normal(size=(5, 6)))
    w = _f32(rng.uniform(0.5, 2.0, size=6))
    y = _f32(rng.normal(size=5))
    data = (jnp.zeros(5, jnp.float32), _f32(rng.normal(size=6)))
    from ocs.prox.library import SumSquares
    x_in = _f32(rng.uniform(0.1, 1.0, size=6))
    x_out = x_in.at[3].set(-1e-6)
    for x, expect_inf in ((x_in, False), (x_out, True)):
        guarded = _evaluator([K], [SumSquares()], LogUtility(w), floor)(x, y, data)
        unguarded = _evaluator([K], [SumSquares()], _NoGuard(w), floor)(x, y, data)
        if expect_inf:
            assert float(guarded["r_primal"]) == np.inf
            assert np.isfinite(float(unguarded["r_primal"]))
        else:
            for key in guarded:
                np.testing.assert_array_equal(np.asarray(guarded[key]),
                                              np.asarray(unguarded[key]))
