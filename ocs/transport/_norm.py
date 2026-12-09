"""The norm of the transport marginal operator, estimated from its products (2026-12-08).

The marginal operator maps a plan X in R^{m x n} to its marginals,
K X = (X 1, X^T 1), with adjoint K^T (u, v) = u 1^T + 1 v^T.  The transport
steps and the residual scales need ||K||_2.  It is estimated here by power
steps on K K^T in the dual space R^{m+n}, from a normal start: each step
applies K^T (the outer sum) and then K (the row and column sums) over row
blocks, so no m x n array is held beyond one block.  No closed form of the
operator's spectrum is used (Miria, 2026-12-08: the variants' analytic norms are
replaced by power estimates from products).

Two estimates are used, as elsewhere in the release:

* ``residual_norm``: ``RESIDUAL_NORM_ITERS`` = 20 power steps, the count
  ``equilibrate._power_norm`` uses for the block norms of the residual test;
* ``step_norm``: ``STEP_NORM_ITERS`` power steps for the steps
  ``tau sigma ||K||^2 <= 0.99``.  A power estimate is a lower bound, and more
  steps keep it within the 1% margin of the step condition.

Both are float64 and cached by shape.  They run eagerly: a caller inside a
traced function must compute them first and pass the value in.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax

from ..solver.equilibrate import STEP_NORM_ITERS

__all__ = ["marginal_norm", "residual_norm", "step_norm", "RESIDUAL_NORM_ITERS", "STEP_NORM_ITERS"]

#: Power steps behind the residual scale, as ``equilibrate._power_norm``.
RESIDUAL_NORM_ITERS = 20

#: Plan entries per row block of a product (float64 temporaries of about 128 MB).
BLOCK_ENTRIES = 1 << 24


@functools.partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _power(m, n, iters, seed):
    f64 = jnp.float64
    mb = max(1, min(m, BLOCK_ENTRIES // max(n, 1)))
    full, rest = m // mb, m % mb

    def kkt(y):
        """K (K^T y) by row blocks of the plan K^T y = u 1^T + 1 v^T."""
        u, v = y[:m], y[m:]

        def body(k, acc):
            rows, cols = acc
            i0 = k * mb
            block = lax.dynamic_slice(u, (i0,), (mb,))[:, None] + v[None, :]
            rows = lax.dynamic_update_slice(rows, jnp.sum(block, axis=1), (i0,))
            return rows, cols + jnp.sum(block, axis=0)

        rows, cols = lax.fori_loop(0, full, body, (jnp.zeros(m, f64), jnp.zeros(n, f64)))
        if rest:
            block = u[full * mb:][:, None] + v[None, :]
            rows = rows.at[full * mb:].set(jnp.sum(block, axis=1))
            cols = cols + jnp.sum(block, axis=0)
        return jnp.concatenate([rows, cols])

    def step(_t, carry):
        y, _s = carry
        w = kkt(y)
        s = jnp.linalg.norm(w) + 1e-30
        return w / s, s

    y = jax.random.normal(jax.random.PRNGKey(seed), (m + n,), f64)
    y = y / (jnp.linalg.norm(y) + 1e-30)
    _y, s = lax.fori_loop(0, iters, step, (y, jnp.asarray(1.0, f64)))
    return jnp.sqrt(s)


@functools.lru_cache(maxsize=64)
def marginal_norm(m, n, iters=RESIDUAL_NORM_ITERS, seed=0):
    """Power estimate of ``||K||_2`` for the ``m x n`` marginal operator, from products."""
    m, n, iters, seed = int(m), int(n), int(iters), int(seed)
    if m < 1 or n < 1 or iters < 1:
        raise ValueError("the marginal operator needs m, n >= 1 and at least one power step")
    # The estimate depends only on the static sizes, so it is evaluated eagerly
    # even when the caller is being traced (a jitted initial state, say).
    with jax.ensure_compile_time_eval(), jax.enable_x64():
        value = float(_power(m, n, iters, seed))
    if not value > 0:
        raise ValueError(f"the power estimate of the marginal operator's norm is {value!r}")
    return value


def residual_norm(m, n):
    """The residual test's block norm of the marginal operator (20 power steps)."""
    return marginal_norm(m, n, RESIDUAL_NORM_ITERS)


def step_norm(m, n):
    """The norm behind the transport steps (``STEP_NORM_ITERS`` power steps)."""
    return marginal_norm(m, n, STEP_NORM_ITERS)
