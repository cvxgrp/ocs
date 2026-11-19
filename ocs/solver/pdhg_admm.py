"""PDHG followed by ADMM, the variant of the paper's variants section, for a general problem family.

The family is  minimize  c^T x + sum_i f_i(K_i x + l_i).  A term whose block is a sum of squares,
f_q(u) = (w_q / 2)||u||_2^2, stays in the x-update (the least-squares terms).  Every other term j, an identity-operator
primal block included, is split with z_j = K_j x + l_j.  One ADMM iteration with parameter rho > 0 is

    x^{k+1}   solves  (sum_q w_q K_q^T K_q + rho sum_j K_j^T K_j) x
                        = -c - sum_q w_q K_q^T l_q + sum_j K_j^T (rho (z_j^k - l_j) - y_j^k),
    z_j^{k+1} = prox_{f_j / rho}(K_j x^{k+1} + l_j + y_j^k / rho),
    y_j^{k+1} = y_j^k + rho (K_j x^{k+1} + l_j - z_j^{k+1}).

The linear system is solved by the conjugate gradient method from x^k, with products by K_i and K_i^T only, to a
relative residual of ``cg_tol``; a step is accepted when the recomputed relative residual is at most ``cg_accept``
(the paper's 1e-6 and 1e-4).  ADMM starts from the point and the duals that PDHG (the method, plain by default) reaches
after ``admm_start`` iterations, with z_j^0 = K_j x^0 + l_j; if PDHG meets the criterion first, its solution is returned.
A point is accepted only by the family's own stopping test, the residual test of the compiled family (or whichever
``accuracy`` it was compiled with) evaluated by ``certificate``: at checks after 10, 30, 70, 150, ... ADMM iterations
the pair (x^k, y) is assessed, where y has the family's dual layout (``meta["routing"]``): w_q (K_q x + l_q) on the rows
of a least-squares term and y_j on the rows of a split term; a primal block has no dual rows.

ADMM converges for every rho > 0 when the x-update is exact; with the x-update solved to a fixed tolerance the variant
accepts a point only by the stopping test, as PDHG does.  Operator-only: no matrix is formed.
"""
from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from ..prox.base import _Scaled
from ..prox.library import SumSquares

__all__ = ["PDHGADMMFamily", "compile_pdhg_admm", "quadratic_weight"]


def quadratic_weight(block):
    """w when the block is (w/2)||u||_2^2 (a SumSquares, possibly scaled), else None."""
    if isinstance(block, SumSquares):
        return 1.0
    if isinstance(block, _Scaled) and isinstance(block.base, SumSquares):
        return float(block.c)
    return None


def _cg(apply_A, b, x0, tol, maxiter):
    """Conjugate gradients for a symmetric positive semidefinite operator; returns (x, iterations)."""
    x, iters = jax.scipy.sparse.linalg.cg(apply_A, b, x0=x0, tol=tol, maxiter=maxiter)
    return x, iters


class PDHGADMMFamily:
    """A family compiled for PDHG followed by ADMM.  ``solve_instance(data)`` returns an ``ocs`` Solution."""

    def __init__(self, family, *, admm_rho=0.1, admm_start=3100, admm_max_iters=20000, cg_tol=1e-6,
                 cg_accept=1e-4, cg_maxiter=500, **compile_kwargs):
        if not (admm_rho > 0 and math.isfinite(admm_rho)):
            raise ValueError(f"admm_rho must be positive and finite, got {admm_rho!r}")
        if int(admm_start) < 0:
            raise ValueError(f"admm_start must be nonnegative, got {admm_start!r}")
        self.family, self.rho = family, float(admm_rho)
        self.admm_start, self.admm_max_iters = int(admm_start), int(admm_max_iters)
        self.cg_tol, self.cg_accept, self.cg_maxiter = float(cg_tol), float(cg_accept), int(cg_maxiter)
        block = int(compile_kwargs.get("block", 100))
        start_kw = dict(compile_kwargs)
        start_kw["max_blocks"] = max(1, math.ceil(self.admm_start / block)) if self.admm_start > 0 else 1
        self.compiled = family.compile(**start_kw)              # the PDHG start, and the stopping test
        self.tol = float(compile_kwargs.get("tol", self.compiled._tol))
        routing = self.compiled.meta.get("routing") or {}
        self._rows = {}                                         # declared term index -> (start, end) in y
        for t in routing.get("terms", []):
            if t.get("role") == "dual" and t.get("rows") is not None:
                self._rows[int(t["declared_term"])] = (int(t["rows"][0]), int(t["rows"][1]))
        self.m_dual = int(routing.get("dual_rows", self.compiled.m))
        self.quad, self.split = [], []
        for i, term in enumerate(family.terms):
            w = quadratic_weight(term.block)
            (self.quad if w is not None else self.split).append((i, term, w))
        if not self.split:
            raise ValueError("variant='pdhg_admm' needs at least one term that is not a sum of squares")
        self.meta = {"variant": "pdhg_admm", "admm_rho": self.rho, "admm_start": self.admm_start,
                     "quadratic_terms": [i for i, _, _ in self.quad], "split_terms": [i for i, _, _ in self.split],
                     "pdhg": self.compiled.meta}

    # ---- the pieces of one instance -------------------------------------------------------------------
    def _offsets(self, data):
        out = {}
        for i, term in enumerate(self.family.terms):
            m = term.op.shape[0]
            l = 0.0 if term.offset_fn is None else term.offset_fn(data)
            out[i] = jnp.broadcast_to(jnp.asarray(l, jnp.float32), (m,))
        return out

    def _cost(self, data):
        n = self.family.n
        if self.family.cost_fn is None:
            return jnp.zeros((n,), jnp.float32)
        return jnp.broadcast_to(jnp.asarray(self.family.cost_fn(data), jnp.float32), (n,))

    def _assess_dual(self, x, ys, l):
        """The family-layout dual of the pair (x, y): w_q (K_q x + l_q) on least-squares rows, y_j on split rows."""
        y = jnp.zeros((self.m_dual,), jnp.float32)
        for i, term, w in self.quad:
            if i in self._rows:
                a, b = self._rows[i]
                y = y.at[a:b].set(w * (term.op.matvec(x) + l[i]))
        for i, term, _ in self.split:
            if i in self._rows:
                a, b = self._rows[i]
                y = y.at[a:b].set(ys[i])
        return y

    def solve_instance(self, data=None, warm_start=None):
        from ..model.compile import Solution
        data = {} if data is None else data
        t0 = time.perf_counter()
        start = self.compiled.solve_instance(data, warm_start=warm_start)
        pdhg_iters = int(start.iters)
        if str(start.status) == "solved":
            start.accuracy_detail = (start.accuracy_detail or "") + " [pdhg_admm: met by PDHG before ADMM]"
            start.variant_info = {"variant": "pdhg_admm", "pdhg_iters": pdhg_iters, "admm_iters": 0,
                                  "seconds": time.perf_counter() - t0}
            return start
        l, c = self._offsets(data), self._cost(data)
        rho = jnp.float32(self.rho)
        x = jnp.asarray(start.x, jnp.float32)
        y_start = None if start.y is None else jnp.asarray(start.y, jnp.float32)
        ys, zs = {}, {}
        for i, term, _ in self.split:
            if y_start is not None and i in self._rows:
                a, b = self._rows[i]
                ys[i] = y_start[a:b]
            else:
                ys[i] = jnp.zeros((term.op.shape[0],), jnp.float32)
            zs[i] = term.op.matvec(x) + l[i]
        quad, split = self.quad, self.split

        def apply_A(v):
            out = jnp.zeros_like(v)
            for _, term, w in quad:
                out = out + w * term.op.rmatvec(term.op.matvec(v))
            for _, term, _ in split:
                out = out + rho * term.op.rmatvec(term.op.matvec(v))
            return out

        def rhs(zs, ys):
            r = -c
            for i, term, w in quad:
                r = r - w * term.op.rmatvec(l[i])
            for i, term, _ in split:
                r = r + term.op.rmatvec(rho * (zs[i] - l[i]) - ys[i])
            return r

        apply_A_j = jax.jit(apply_A)
        checks, nxt, k, cg_total = [], 10, 0, 0
        status, termination, detail, cert = "inaccurate", "iteration_limit", "", None
        while k < self.admm_max_iters:
            b = rhs(zs, ys)
            bn = float(jnp.linalg.norm(b))
            x_new, accepted = x, False
            for _ in range(3):                                 # up to three CG rounds from the last point
                x_new, _ = _cg(apply_A_j, b, x_new, self.cg_tol, self.cg_maxiter)
                cg_total += 1
                rel = float(jnp.linalg.norm(apply_A_j(x_new) - b)) / max(bn, 1e-30)
                if rel <= self.cg_accept:
                    accepted = True
                    break
            if not accepted:
                status, termination = "inaccurate", "cg_not_accepted"
                detail = f"the x-update kept a relative residual of {rel:.3e} > cg_accept {self.cg_accept:g}"
                break
            x = x_new
            for i, term, _ in split:
                v = term.op.matvec(x) + l[i]
                zs[i] = term.block.prox(v + ys[i] / rho, 1.0 / rho)
                ys[i] = ys[i] + rho * (v - zs[i])
            k += 1
            if k == nxt or k == self.admm_max_iters:
                nxt = 2 * nxt + 10
                y_full = self._assess_dual(x, ys, l)
                cert = self.compiled.certificate(x, y_full, data)
                rp, rd = float(cert["r_primal"]), float(cert["r_dual"])
                checks.append({"admm_iters": k, "r_primal": rp, "r_dual": rd})
                if math.isfinite(rp) and math.isfinite(rd) and rp <= self.tol and rd <= self.tol:
                    status, termination = "solved", "criterion"
                    break
        y_full = self._assess_dual(x, ys, l)
        if cert is None:
            cert = self.compiled.certificate(x, y_full, data)
        residual = max(float(cert["r_primal"]), float(cert["r_dual"]))
        sol = Solution(x=x, y=y_full, iters=pdhg_iters + k, residual=residual, status=status, termination=termination,
                       accuracy_criterion="relative_residuals",
                       accuracy_detail=(f"pdhg_admm: {pdhg_iters} PDHG then {k} ADMM iterations (rho {self.rho:g}); "
                                        + detail))
        sol.variant_info = {"variant": "pdhg_admm", "pdhg_iters": pdhg_iters, "admm_iters": k, "cg_rounds": cg_total,
                            "checks": checks, "seconds": time.perf_counter() - t0}
        return sol

    def certificate(self, x, y, data=None):
        return self.compiled.certificate(x, y, data)


def compile_pdhg_admm(family, **kwargs):
    return PDHGADMMFamily(family, **kwargs)
