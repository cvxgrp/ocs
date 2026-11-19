"""ocs.whiten.WhitenedRows (0.3.9): grouped equality rows whitened from operator products.

The whitened rows L K x = L b have the solutions of K x = b, so an LP with them reaches the same optimum; the operator
is an exact composition (adjoint test); each group of the whitened rows has second moment close to the identity.
"""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

import ocs
from ocs.whiten import WhitenedRows


def _rows(m_pairs=64, n=256, corr=0.98, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(m_pairs, n))
    other = corr * base + np.sqrt(1 - corr ** 2) * rng.normal(size=(m_pairs, n))
    Kd = np.stack([base, other], axis=1).reshape(2 * m_pairs, n).astype(np.float32) / np.sqrt(n)
    K = ocs.LinearOperator.from_forward(lambda v: jnp.asarray(Kd) @ v, n=n, m=2 * m_pairs)
    return Kd, K, rng


def test_whitened_groups_have_identity_second_moment():
    Kd, K, _ = _rows()
    W = WhitenedRows(K, 2, probes=4096, seed=3)
    assert W.groups == 64 and W.k == 2 and max(W.record["cond"]) > 50
    LK = np.einsum("gij,gjn->gin", W.L.astype(np.float64), Kd.astype(np.float64).reshape(64, 2, -1))
    M = np.einsum("gin,gjn->gij", LK, LK)                          # exact second moment of the whitened rows
    assert np.max(np.abs(M - np.eye(2)[None])) < 0.2


def test_whitened_operator_is_an_exact_composition():
    Kd, K, rng = _rows()
    W = WhitenedRows(K, 2, probes=64)
    x = rng.normal(size=Kd.shape[1]).astype(np.float32)
    y = rng.normal(size=Kd.shape[0]).astype(np.float32)
    Lb = W.L.astype(np.float64)
    ref = np.einsum("gij,gj->gi", Lb, (Kd.astype(np.float64) @ x).reshape(-1, 2)).reshape(-1)
    np.testing.assert_allclose(np.asarray(W.operator.matvec(jnp.asarray(x)), np.float64), ref, rtol=1e-4, atol=1e-5)
    lhs = float(np.asarray(W.operator.matvec(jnp.asarray(x)), np.float64) @ y)
    rhs = float(x @ np.asarray(W.operator.rmatvec(jnp.asarray(y)), np.float64))
    assert abs(lhs - rhs) <= 1e-4 * max(abs(lhs), 1.0)
    np.testing.assert_allclose(W.duals(W.rows(y) * 0 + y), np.einsum("gji,gj->gi", Lb, y.reshape(-1, 2)).reshape(-1))


def test_lp_with_whitened_rows_reaches_the_same_optimum():
    Kd, K, rng = _rows()
    n = Kd.shape[1]
    x0 = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    b = (Kd @ x0).astype(np.float32)
    c = rng.uniform(0.5, 1.5, size=n).astype(np.float32)
    kw = dict(tol=1e-4, block=100, max_blocks=2000, accuracy="relative_residuals")
    x = ocs.Variable(n)
    plain = ocs.minimize([ocs.nonneg(x), ocs.equality(K @ x - ocs.Parameter("b"))], cost=ocs.Parameter("c"))
    s0 = plain.compile(**kw).solve_instance({"b": jnp.asarray(b), "c": jnp.asarray(c)})
    W = WhitenedRows(K, 2)
    xw = ocs.Variable(n)
    white = ocs.minimize([ocs.nonneg(xw), ocs.equality(W.operator @ xw - ocs.Parameter("b"))], cost=ocs.Parameter("c"))
    s1 = white.compile(**kw).solve_instance({"b": jnp.asarray(W.rows(b)), "c": jnp.asarray(c)})
    assert s0.status == "solved" and s1.status == "solved"
    j0 = float(c.astype(np.float64) @ np.asarray(s0.x, np.float64))
    j1 = float(c.astype(np.float64) @ np.asarray(s1.x, np.float64))
    assert abs(j1 - j0) <= 2e-3 * max(abs(j0), 1.0), (j1, j0)
    # the returned point satisfies the ORIGINAL rows to the tolerance's order
    r = Kd.astype(np.float64) @ np.asarray(s1.x, np.float64) - b
    assert np.linalg.norm(r) <= 1e-2 * max(np.linalg.norm(b), 1.0)


@pytest.mark.parametrize("bad", [dict(k=1), dict(k=3), dict(k=2, probes=0)])
def test_argument_checks(bad):
    _, K, _ = _rows()
    with pytest.raises(ValueError):
        WhitenedRows(K, **bad)
