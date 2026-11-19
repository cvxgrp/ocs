"""Matrix-free CGLS for the pure least-squares regime.

The restart-PDHG engine is the solver for the composite problem
``g(x) + sum_i f_i(K_i x + l_i)``.  But a *pure* least-squares problem

    minimize_x  1/2 || K x - b ||_2^2   (optionally + (rho/2)||x||^2)

with no other term is exactly the conjugate-gradient / LSQR regime Boyd flagged:
first-order splitting plateaus on it, while CG on the normal equations
``(K^T K + rho I) x = K^T b`` converges in O(sqrt(kappa)) matvecs.  This is NOT a
substitute for the PDHG engine on composite problems -- it is the specialised path
for the one case (a lone quadratic through an operator) where CG is the right tool.
Accessed through matvec/rmatvec only; the operator is never formed.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from .stopping import FLOOR, stable_norm, relative_ratio


def dual_ratio(gradient_norm, r_norm, norm):
    """The dual ratio of the pair (s, s): ||K^T s|| / max(||K^T s||, theta ||K|| ||s||)."""
    return relative_ratio(gradient_norm, jnp.maximum(gradient_norm, FLOOR * norm * r_norm))


def stopping_ratio(gradient_norm, r_norm, kx_norm, b_norm, norm):
    """The criterion e-stop-res on a least-squares block: the smaller of its two pairs.

    The pair (s, s) has ``dual_ratio``, and the pair at the minimizer (0, 0) has
    the primal ratio ||s|| / max(||K x||, ||b||)."""
    return jnp.minimum(dual_ratio(gradient_norm, r_norm, norm),
                       relative_ratio(r_norm, jnp.maximum(kx_norm, b_norm)))


def make_cgls_solver(matvec, rmatvec, n, m, *, iters=200, rho=0.0, tol=1e-8, norm=None):
    """Return a jitted, vmap-able solver for  min 1/2||K x - b||^2 + (rho/2)||x||^2.

    Returns solve(b, x0) -> (x, k, rel_resid).  With ``norm`` = ||K||_2 and
    rho = 0, it stops on the criterion e-stop-res and rel_resid is
    ``stopping_ratio`` of the returned point.  Otherwise rel_resid is the relative
    normal-equation residual divided by max(||K^T b||, ||K^T(Kx-b)||,
    rho*||x||), matching the free/smooth primal KKT normalization."""
    rho = float(rho)
    if norm is not None and rho != 0.0:
        raise ValueError("the criterion e-stop-res applies to CGLS with rho = 0")

    def solve(b, x0):
        Ktb = rmatvec(b)
        nrm0 = stable_norm(Ktb)
        b_norm = stable_norm(b)

        def stops(r, gamma):
            if norm is None:
                return relative_ratio(jnp.sqrt(gamma), nrm0) <= tol
            return stopping_ratio(jnp.sqrt(gamma), stable_norm(r), stable_norm(b - r),
                                  b_norm, norm) <= tol

        # CGLS (Bjorck): r = b - Kx (range space), s = K^T r - rho x (normal eq residual)
        x = x0
        r = b - matvec(x)
        s = rmatvec(r) - rho * x
        p = s
        gamma = jnp.dot(s, s)
        # In float32 the recurrence reaches an accuracy floor and then, if iterated
        # further, DIVERGES (denom -> 0, alpha blows up).  Keep the best iterate seen
        # and stop once the residual grows well past that best -- robust to any tol.
        # Under e-stop-res the guard watches ||r||, which CGLS decreases at every
        # step in exact arithmetic.  ||K^T r|| need not decrease on an ill-conditioned
        # K, and growing by a factor of 2 there is not divergence.
        guard = (lambda r, gamma: gamma) if norm is None else (lambda r, gamma: jnp.dot(r, r))
        limit = 4.0 if norm is None else 1.0201
        h = guard(r, gamma)
        x_best, g_best = x, h

        def cond(st):
            _x, _r, _s, _p, _g, k, _xb, gb, done, h = st
            return (k < iters) & ~done & (h < limit * gb + 1e-30)

        def body(st):
            x, r, s, p, gamma, k, x_best, g_best, _done, _h = st
            q = matvec(p)
            denom = jnp.dot(q, q) + rho * jnp.dot(p, p) + 1e-30
            alpha = gamma / denom
            x = x + alpha * p
            r = r - alpha * q
            s = rmatvec(r) - rho * x
            gamma_new = jnp.dot(s, s)
            beta = gamma_new / (gamma + 1e-30)
            p = s + beta * p
            h_new = guard(r, gamma_new)
            k = k + 1
            done = stops(r, gamma_new)
            better = (h_new < g_best) | done
            x_best = jnp.where(better, x, x_best)
            g_best = jnp.where(h_new < g_best, h_new, g_best)
            return (x, r, s, p, gamma_new, k, x_best, g_best, done, h_new)

        x, r, s, p, gamma, k, x_best, g_best, _done, _h = lax.while_loop(
            cond, body, (x, r, s, p, gamma, 0, x_best, g_best, stops(r, gamma), h))
        # A recurrence residual can drift in float32. Report the optimality
        # residual of the point actually returned, using the operator again.
        kx = matvec(x_best)
        gradient = rmatvec(kx - b)
        actual = gradient + rho * x_best
        actual_norm = stable_norm(actual)
        if norm is None:
            residual = relative_ratio(actual_norm, jnp.maximum(nrm0, jnp.maximum(
                stable_norm(gradient), stable_norm(rho * x_best))))
        else:
            residual = stopping_ratio(actual_norm, stable_norm(kx - b), stable_norm(kx), b_norm, norm)
        valid = (jnp.all(jnp.isfinite(b)) & jnp.all(jnp.isfinite(x0))
                 & jnp.all(jnp.isfinite(x_best)))
        return x_best, k, jnp.where(valid, residual, jnp.inf)

    return jax.jit(jax.vmap(solve))
