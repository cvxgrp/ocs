"""Whitening of grouped equality rows from operator products (0.3.9).

For an equality block ``K x = b`` whose rows come in groups of ``k`` (rows ``g k`` to ``g k + k - 1``) that are
correlated within each group, ``WhitenedRows`` estimates the ``k x k`` second moment of each group,

    G_g = E[(K xi)_g (K xi)_g^T],   xi Rademacher,

from ``probes`` forward products, and returns the operator ``L K`` with ``L = blockdiag(L_g)``, ``L_g = G_g^{-1/2}``.
The constraint ``L K x = L b`` has the same solutions as ``K x = b`` (each ``L_g`` is invertible), so the problem,
its feasible set and its optimum are unchanged.  Only the rows change: they are uncorrelated within each group, which
is the full metric of the equality block applied as a change of rows.  ``K`` is reached through ``matvec`` and
``rmatvec`` only; the only dense algebra is on the ``k x k`` moments.

Use: ``W = WhitenedRows(K, k)``; declare ``ocs.equality(W.operator @ x - b_param)`` with data ``W.rows(b)``; a dual
``y`` of the whitened rows maps back to the original rows as ``W.duals(y)`` (``L^T y``).
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from .operators.base import LinearOperator

_HI = jax.lax.Precision.HIGHEST


class _Whitened(LinearOperator):
    def __init__(self, op, L):
        super().__init__(op.shape)
        self.op, self.L = op, jnp.asarray(L, jnp.float32)
        self.groups, self.k = int(L.shape[0]), int(L.shape[1])

    def matvec(self, x):
        u = self.op.matvec(x).reshape(self.groups, self.k)
        return jnp.einsum("gij,gj->gi", self.L, u, precision=_HI).reshape(-1)

    def rmatvec(self, y):
        v = jnp.einsum("gji,gj->gi", self.L, y.reshape(self.groups, self.k), precision=_HI).reshape(-1)
        return self.op.rmatvec(v)


class WhitenedRows:
    """``L K`` for the rows of ``op`` in consecutive groups of ``k``, ``L_g = G_g^{-1/2}`` from ``probes`` products.

    ``seed`` fixes the Rademacher probes (``jax.random.PRNGKey(seed)``, split once per probe).  ``record`` gives,
    per group, the condition number of ``G_g`` and, for ``k = 2``, the correlation of its two rows.
    """

    def __init__(self, op, k, probes=512, seed=11):
        m, n = op.shape
        if int(k) != k or k < 2 or m % k:
            raise ValueError("the group size k must be an integer >= 2 that divides the number of rows")
        if int(probes) != probes or probes < 1:
            raise ValueError("probes must be a positive integer")
        self.k, self.groups, self.probes, self.seed = int(k), m // int(k), int(probes), int(seed)
        key = jax.random.PRNGKey(self.seed)
        G = np.zeros((self.groups, self.k, self.k))
        for _ in range(self.probes):
            key, sub = jax.random.split(key)
            xi = jax.random.rademacher(sub, (n,), dtype=jnp.float32)
            w = np.asarray(op.matvec(xi), np.float64).reshape(self.groups, self.k)
            G += w[:, :, None] * w[:, None, :]
        G /= self.probes
        ev, U = np.linalg.eigh(G)
        if not np.all(np.isfinite(ev)) or not np.all(ev > 0):
            raise ValueError("a group's estimated second moment is not positive definite: its rows are "
                             "linearly dependent or zero, so they cannot be whitened")
        self.L = np.einsum("gij,gj,gkj->gik", U, 1.0 / np.sqrt(ev), U).astype(np.float32)
        self._L64 = self.L.astype(np.float64)
        self.operator = _Whitened(op, self.L)
        cond = (ev[:, -1] / ev[:, 0]).tolist()
        corr = ([float(G[g, 0, 1] / np.sqrt(G[g, 0, 0] * G[g, 1, 1])) for g in range(self.groups)]
                if self.k == 2 else None)
        self.record = {"groups": self.groups, "k": self.k, "probes": self.probes, "seed": self.seed,
                       "cond": cond, "correlation": corr}

    def rows(self, b):
        """``L b``: the right-hand side of the whitened rows (float32)."""
        b64 = np.asarray(b, np.float64).reshape(self.groups, self.k)
        return np.einsum("gij,gj->gi", self._L64, b64).astype(np.float32).reshape(-1)

    def duals(self, y):
        """``L^T y``: a dual of the whitened rows as a dual of the original rows (float64)."""
        y64 = np.asarray(y, np.float64).reshape(self.groups, self.k)
        return np.einsum("gji,gj->gi", self._L64, y64).reshape(-1)
