"""The transport start reaches the marginal operator only through its products.

The start potentials solve K K^T y = -(K c + mu b) by conjugate gradients, with
K X = (X 1, X^T 1) applied as an adjoint product followed by a forward product
(``gram_rows``). These tests check the solve against the system it solves,
against an independent float64 solution formed here (test side only), on an
operator that is not the transport operator, with ragged row chunks, and in the
streamed and batched starts that share it. They run on the CPU.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ocs.transport import _first_order as fo


def instance(m, n, seed, mu=.7):
    rng = np.random.default_rng(seed)
    cost = rng.random((m, n)).astype(np.float32)
    p = rng.random(m).astype(np.float32) + .1
    q = rng.random(n).astype(np.float32) + .1
    q *= p.sum(dtype=np.float64) / q.sum(dtype=np.float64)
    return cost, p, q.astype(np.float32), np.float32(mu)


def k_adjoint(u, v):
    return u[:, None] + v[None, :]


def k_forward(x):
    return np.sum(x, axis=1), np.sum(x, axis=0)


def reference_plan_direction(cost, p, q, mu):
    """K^T y for the minimum-norm float64 solution of K K^T y = -(K c + mu b).

    Formed by a dense pseudo-inverse of the explicit (m + n) x (m + n) Gram
    matrix, which only this test builds.
    """
    m, n = cost.shape
    c = cost.astype(np.float64)
    gram = np.block([[n * np.eye(m), np.ones((m, n))], [np.ones((n, m)), m * np.eye(n)]])
    rhs = -np.concatenate([c.sum(1) + mu * p, c.sum(0) + mu * q])
    y = np.linalg.pinv(gram) @ rhs
    return k_adjoint(y[:m], y[m:])


@pytest.mark.parametrize("m,n,seed", [(9, 9, 0), (7, 12, 1), (16, 5, 2)])
def test_the_start_solves_the_gram_system(m, n, seed):
    cost, p, q, mu = instance(m, n, seed)
    rhs_r, rhs_c = k_forward(cost.astype(np.float64))
    rhs_r = -(rhs_r + mu * p); rhs_c = -(rhs_c + mu * q)
    state = fo.centered_initial_state(jnp.asarray(cost), jnp.asarray(p), jnp.asarray(q), mu)
    u, v = np.asarray(state[1], np.float64), np.asarray(state[2], np.float64)
    gr, gc = k_forward(k_adjoint(u, v))
    res = np.sqrt(np.sum((gr - rhs_r) ** 2) + np.sum((gc - rhs_c) ** 2))
    assert res <= 1e-5 * np.sqrt(np.sum(rhs_r ** 2) + np.sum(rhs_c ** 2))
    # Every solution gives the same K^T y, so the plan iterates match the float64 reference.
    ref = reference_plan_direction(cost, p, q, mu)
    assert np.max(np.abs(k_adjoint(u, v) - ref)) <= 1e-5 * np.max(np.abs(ref))
    # The primal start stays zero and the counter at zero.
    assert not np.any(np.asarray(state[0]))
    assert int(state[-1]) == 0


def test_conjugate_gradients_use_few_products_on_the_transport_operator():
    # Not assumed by the code: K K^T has three distinct nonzero eigenvalues
    # (n, m, m + n), so the products stop after a handful of steps.
    cost, p, q, mu = instance(40, 30, 3)
    row, col = jnp.sum(jnp.asarray(cost), 1), jnp.sum(jnp.asarray(cost), 0)
    _u, _v, k = fo.gram_start(row, col, jnp.asarray(p), jnp.asarray(q), mu, fo.gram_rows(40, 30))
    assert 1 <= int(k) <= 6


def test_gram_start_solves_a_generic_operator_through_its_products():
    # A random operator in place of K: the solver sees only its two products.
    rng = np.random.default_rng(4)
    m, n, d = 6, 5, 40
    a = rng.standard_normal((m + n, d)).astype(np.float32)
    aj = jnp.asarray(a)

    def apply_gram(ur, uc):
        z = aj @ (aj.T @ jnp.concatenate([ur, uc]))
        return z[:m], z[m:]

    kr = rng.standard_normal(m).astype(np.float32); kc = rng.standard_normal(n).astype(np.float32)
    p = rng.random(m).astype(np.float32); q = rng.random(n).astype(np.float32); mu = np.float32(.3)
    u, v, k = fo.gram_start(jnp.asarray(kr), jnp.asarray(kc), jnp.asarray(p), jnp.asarray(q), mu,
                            apply_gram, max_steps=200)
    a64 = a.astype(np.float64)
    want = np.linalg.solve(a64 @ a64.T, -np.concatenate([kr + mu * p, kc + mu * q]))
    got = np.concatenate([np.asarray(u), np.asarray(v)])
    assert np.linalg.norm(got - want) <= 1e-3 * np.linalg.norm(want)
    assert int(k) < 200


@pytest.mark.parametrize("m,n,entries", [(7, 5, 10), (11, 3, 9), (4, 9, 1), (5, 5, 10 ** 6)])
def test_row_chunks_with_a_ragged_tail_match_the_dense_products(m, n, entries):
    rng = np.random.default_rng(m * n)
    ur = rng.standard_normal(m).astype(np.float32); uc = rng.standard_normal(n).astype(np.float32)
    gr, gc = fo.gram_rows(m, n, chunk_entries=entries)(jnp.asarray(ur), jnp.asarray(uc))
    wr, wc = k_forward(k_adjoint(ur.astype(np.float64), uc.astype(np.float64)))
    np.testing.assert_allclose(np.asarray(gr), wr, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(gc), wc, rtol=1e-5, atol=1e-5)


def test_the_streamed_start_equals_the_resident_start():
    from ocs.transport import _stream
    n, mu = 10, np.float32(.4)
    cost, p, q, _ = instance(n, n, 5)
    blocks = [(0, 4), (4, 10)]
    rowv = np.sum(cost, axis=1)
    colp = np.stack([np.sum(cost[a:b], axis=0) for a, b in blocks])
    s = _stream._init_final(jnp.asarray(rowv), jnp.asarray(colp), jnp.asarray(p), jnp.asarray(q), mu,
                            np.float32(2 * np.sqrt(n)))
    r = fo.centered_initial_state(jnp.asarray(cost), jnp.asarray(p), jnp.asarray(q), mu)
    np.testing.assert_allclose(np.asarray(s[0]), np.asarray(r[1]), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(s[1]), np.asarray(r[2]), rtol=1e-5, atol=1e-6)


def test_the_batched_start_equals_each_lane():
    b, n, mu = 3, 8, np.float32(.5)
    lanes = [instance(n, n, 10 + i)[:3] for i in range(b)]
    c, p, q = (jnp.asarray(np.stack(z)) for z in zip(*lanes))
    batched = jax.vmap(lambda c, p, q: fo.centered_initial_state(c, p, q, mu, step_norm=np.float32(4)))(c, p, q)
    for i in range(b):
        one = fo.centered_initial_state(c[i], p[i], q[i], mu, step_norm=np.float32(4))
        np.testing.assert_allclose(np.asarray(batched[1][i]), np.asarray(one[1]), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(np.asarray(batched[2][i]), np.asarray(one[2]), rtol=1e-5, atol=1e-6)
