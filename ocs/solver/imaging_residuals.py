"""Relative residuals (criterion e-stop-res) of the no-DC Fourier/TV imaging family.

Development code beside ``imaging_streamed``.  The family

    minimize  1/2 ||F x - b||^2 + lam sum_v ||(D x)_v||_2   subject to  x >= 0

in the block form of the general path:

* block 1, smooth: K_1 = F (the masked unitary FFT, real then imaginary
  parts), b_1 = -b, f_1 = 1/2 ||.||^2.  Its exact pair is
  (s_1, grad f_1(s_1)); its dual is recovered from x, as the general path's
  ``make_dual_repair`` recovers smooth dual blocks, so a supplied data dual
  does not enter;
* block 2: K_2 = D (unit-spacing Neumann forward differences, one 3-vector per
  voxel), b_2 = 0, f_2 = lam sum_v ||.||_2 (``GroupL2(lam, 3)``);
* the primal block g = I(x >= 0) (an indicator, with K = I and b = 0).

The residuals are those of ``ocs.solver.stopping.make_pair_residual_components``
for these blocks, with nu_1 and nu_2 the 20-step power estimates of ||F||_2 and
||D||_2 from the operators' products (the block norms compile estimates with
``equilibrate._power_norm``), supplied by the family, and theta = FLOOR.  No
closed form of either norm is used (Miria, 2026-12-08):

    s_2 = D x, P_2 = ||D x||,  y_g = -(F^T y_1 + D^T w),
    C = max(nu_1 ||y_1||, nu_2 ||w||, ||y_g||),
    Y_2 = max(||w||, theta C / nu_2),  t_2 = P_2 / Y_2,
    zbar_2 = prox_{t_2 f_2}(s_2 + t_2 w),  ybar_2 = w + (s_2 - zbar_2) / t_2,
    P_g = ||x||,  Y_g = max(||F^T y_1||, ||D^T w||, theta C),  t_g = P_g / Y_g,
    zbar_g = max(x + t_g y_g, 0),  ybar_g = y_g + (x - zbar_g) / t_g,
    e_p = max(||s_2 - zbar_2|| / P_2, ||x - zbar_g|| / P_g),
    D = max(||F^T ybar_1||, ||D^T ybar_2||, ||ybar_g||, theta nu_1 ||ybar_1||, theta nu_2 ||ybar_2||),
    e_d = ||F^T ybar_1 + D^T ybar_2 + ybar_g|| / D,

with ybar_1 = y_1 = grad f_1(s_1), 0/0 = 0, the zero-scale conventions of
``_exact_pair``, and the indicator's zero-dual case (y_g = 0 gives
(max(x, 0), 0)).  The zero pair of the general path is the third test,
max(||s_1|| / P_1, ||D x|| / P_2, ||x - max(x, 0)|| / P_g) with dual residual 0.
They depend on (x, w) and the data alone.

Operator-only: F and F^T are applied once each through the family's float64
engine (``TiledEngine.F_host`` and ``FT_host``: one global FFT, chunked masked
gather and scatter), D and D^T only as slab stencils with a one-plane halo.
Every 3n-sized quantity lives on the device one slab at a time, in two passes
over the slabs of the iteration; the n-sized float64 vectors x and F^T y_1 are
the only resident ones.  Arithmetic is float64, as the family's assessment.

``data_scale``, ``tv_scale`` and ``objective_scale`` (alpha_1, alpha_2, gamma)
evaluate the rescaled family of the invariance paragraph, K_i' = alpha_i K_i,
b_i' = alpha_i b_i, f_i' = gamma f_i(./alpha_i), with the supplied TV dual
taken as the unscaled family's w (it is multiplied by gamma/alpha_2 here).
They are 1 for the family itself.
"""
from __future__ import annotations

import math
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from .stopping import FLOOR

f64 = jnp.float64


def _ratio(num, den):
    """``stopping.relative_ratio`` on host floats: 0/0 = 0, a/0 = inf."""
    if not (math.isfinite(num) and math.isfinite(den)):
        return math.inf
    if den > 0:
        return num / den
    return 0.0 if num == 0 else math.inf


def _graph_error(distance, scale, dual_scale, step):
    """``_exact_pair``'s error for a block, from its distance and scales."""
    if not (math.isfinite(scale) and math.isfinite(dual_scale) and math.isfinite(step)
            and step > 0 and math.isfinite(distance)):
        return math.inf
    if scale > 0 and dual_scale > 0:
        return _ratio(distance, scale)
    return 0.0 if distance == 0 else math.inf


class ImagingResiduals:
    """e_p and e_d of the imaging family at a supplied (x, w)."""

    def __init__(self, shape, T, engine, b, lam, *, nu_data, nu_tv):
        self.shape = tuple(int(s) for s in shape)
        self.nu_data, self.nu_tv = float(nu_data), float(nu_tv)
        if not all(math.isfinite(v) and v > 0 for v in (self.nu_data, self.nu_tv)):
            raise ValueError("the block norms must be finite and positive")
        D, H, W = self.shape
        self.T = int(T)
        if D % self.T:
            raise ValueError("the slab width must divide the first grid dimension")
        self.ns = D // self.T
        self.engine = engine
        self.b = np.asarray(b)
        self.b_norm = math.sqrt(float(np.sum(np.square(self.b, dtype=np.float64))))
        self.lam = float(lam)
        self._built = False

    def _build(self):
        D, H, W = self.shape
        T = self.T
        slab = T * H * W

        def halo(x, start, last):
            if last:
                z = lax.dynamic_slice(x, (start,), (slab,)).reshape(T, H, W)
                return jnp.concatenate((z, z[-1:]), 0)
            return lax.dynamic_slice(x, (start,), (slab + H * W,)).reshape(T + 1, H, W)

        def grad(z):
            # D on T planes from T + 1 (the halo is replicated on the last slab).
            dx = z[1:] - z[:-1]
            dy = jnp.pad(z[:T, 1:] - z[:T, :-1], ((0, 0), (0, 1), (0, 0)))
            dz = jnp.pad(z[:T, :, 1:] - z[:T, :, :-1], ((0, 0), (0, 0), (0, 1)))
            return jnp.stack((dx, dy, dz), -1)

        def adj(v, prev, last):
            # D^T on a (T, H, W, 3) slab; prev is the x component on the plane before it.
            vx = v[..., 0]
            if last:
                vx = vx.at[-1].set(0.0)
            a = jnp.concatenate((prev[None], vx[:-1]), 0) - vx
            dy = v[:, :-1, :, 1]
            dz = v[:, :, :-1, 2]
            a = a + jnp.pad(dy, ((0, 0), (1, 0), (0, 0))) - jnp.pad(dy, ((0, 0), (0, 1), (0, 0)))
            a = a + jnp.pad(dz, ((0, 0), (0, 0), (1, 0))) - jnp.pad(dz, ((0, 0), (0, 0), (0, 1)))
            return a

        def common(x, ws32, wprev32, kty1, plane, a2, wscale, last):
            start = plane * (H * W)
            xh = halo(x, start, last)
            xs = xh[:T]
            kty1s = lax.dynamic_slice(kty1, (start,), (slab,)).reshape(T, H, W)
            ws = wscale * ws32.astype(f64)
            wprev = wscale * wprev32.astype(f64)
            g = grad(xh)
            dtw = a2 * adj(ws, wprev, last)          # K_2'^T w'
            y_g = -(kty1s + dtw)                     # -(K^T y + c), c = 0
            return xs, kty1s, ws, g, dtw, y_g

        def first(x, ws32, wprev32, kty1, plane, a2, wscale, last):
            xs, kty1s, ws, g, dtw, y_g = common(x, ws32, wprev32, kty1, plane, a2, wscale, last)
            dx = a2 * g
            finite = jnp.all(jnp.isfinite(ws32)) & jnp.all(jnp.isfinite(xs))
            neg = jnp.minimum(xs, 0.0)
            return jnp.stack([jnp.sum(dx * dx), jnp.sum(ws * ws), jnp.sum(dtw * dtw),
                              jnp.sum(y_g * y_g), jnp.sum(xs * xs),
                              jnp.sum(jnp.sqrt(jnp.sum(g * g, axis=-1))),
                              1.0 - finite.astype(f64), jnp.sum(neg * neg)]), jnp.min(xs)

        def second(x, ws32, wprev32, ybprev, kty1, plane, a2, wscale, lamp,
                   t2, act2, tg, actg, zerog, last):
            xs, kty1s, ws, g, _dtw, y_g = common(x, ws32, wprev32, kty1, plane, a2, wscale, last)
            s2 = a2 * g                              # K_2' x + b_2', b_2 = 0
            v = s2 + t2 * ws
            nv = jnp.sqrt(jnp.sum(v * v, axis=-1, keepdims=True))
            shrink = jnp.maximum(0.0, 1.0 - t2 * lamp / jnp.where(nv > 0, nv, 1.0))
            zbar2 = jnp.where(nv > 0, shrink * v, 0.0)       # prox of t_2 lam' ||.||_2 per voxel
            d2 = s2 - zbar2
            yb2 = jnp.where(act2, ws + d2 / t2, ws)
            dtyb = a2 * adj(yb2, ybprev, last)
            zg = jnp.maximum(xs + tg * y_g, 0.0)             # projection onto x >= 0
            dg = xs - zg
            ybg = jnp.where(zerog, 0.0, jnp.where(actg, y_g + dg / tg, y_g))
            total = (kty1s + dtyb) + ybg
            return jnp.stack([jnp.sum(d2 * d2), jnp.sum(dtyb * dtyb), jnp.sum(dg * dg),
                              jnp.sum(ybg * ybg), jnp.sum(total * total),
                              jnp.sum(yb2 * yb2)]), yb2[-1, :, :, 0]

        self._first = jax.jit(first, static_argnames=("last",))
        self._second = jax.jit(second, static_argnames=("last",))
        self._norm = jax.jit(jnp.linalg.norm)
        self._built = True

    def evaluate(self, x, w, *, tol, data_scale=1.0, tv_scale=1.0, objective_scale=1.0):
        """Return the residual report of (x, w); ``x`` (n,), ``w`` (D, H, W, 3)."""
        D, H, W = self.shape
        T, ns = self.T, self.ns
        a1, a2, gam = float(data_scale), float(tv_scale), float(objective_scale)
        if not all(math.isfinite(a) and a > 0 for a in (a1, a2, gam)):
            raise ValueError("block and objective scales must be positive and finite")
        t0 = time.monotonic()
        x = np.asarray(x)
        w = np.asarray(w).reshape(D, H, W, 3)
        if x.shape != (D * H * W,):
            raise ValueError("wrong primal shape")
        if not self._built:
            self._build()
        eng = self.engine
        with jax.enable_x64():
            x64 = jnp.asarray(x, f64)
            # One host 2k float64 vector, updated in place: F x, then
            # s_1' = alpha_1 (F x - b), then y_1 = grad f_1'(s_1').
            s1 = eng.F_host(x64)                         # F x (host, float64)
            scale1 = a1 * max(float(np.linalg.norm(s1)), self.b_norm)
            np.subtract(s1, self.b, out=s1)
            s1 *= a1                                     # K_1' x + b_1'
            s1_norm = float(np.linalg.norm(s1))
            fit = 0.5 * float(s1 @ s1) / (a1 * a1)       # 1/2 ||F x - b||^2
            s1 *= gam / (a1 * a1)                        # the recovered dual y_1
            y1_norm = float(np.linalg.norm(s1))
            data_finite = bool(np.isfinite(self.b).all())
            kty1 = a1 * eng.FT_host(s1)                  # K_1'^T y_1 (device n)
            del s1
            kty1_norm = float(self._norm(kty1))
            wscale = np.float64(gam / a2)
            zero_plane = np.zeros((H, W), w.dtype)
            sums1 = jnp.zeros(8, f64)
            xmin = math.inf
            for s in range(ns):
                lo = s * T
                last = s == ns - 1
                wprev = w[lo - 1, :, :, 0] if s > 0 else zero_plane
                out, smin = self._first(x64, w[lo:lo + T], wprev, kty1, jnp.int32(lo),
                                        np.float64(a2), wscale, last=last)
                sums1 = sums1 + out
                xmin = min(xmin, float(smin))
            dx2, w2, dtw2, yg2, x2, tv, nonfinite, neg2 = (float(v) for v in np.asarray(sums1))
            nu1, nu2 = a1 * self.nu_data, a2 * self.nu_tv
            step_scale = max(nu1 * y1_norm, nu2 * math.sqrt(w2), math.sqrt(yg2))   # C, ||c|| = 0
            scale2, dual2 = math.sqrt(dx2), max(math.sqrt(w2), FLOOR * step_scale / nu2)
            act2 = scale2 > 0 and dual2 > 0
            t2 = scale2 / dual2 if act2 else 1.0
            x_norm = math.sqrt(x2)
            dual_g = max(kty1_norm, math.sqrt(dtw2), FLOOR * step_scale)
            actg = x_norm > 0 and dual_g > 0
            tg = x_norm / dual_g if actg else 1.0
            zerog = math.sqrt(yg2) == 0
            lamp = np.float64(gam * self.lam / a2)
            sums2 = jnp.zeros(6, f64)
            ybprev = jnp.zeros((H, W), f64)
            for s in range(ns):
                lo = s * T
                last = s == ns - 1
                wprev = w[lo - 1, :, :, 0] if s > 0 else zero_plane
                out, ybprev = self._second(x64, w[lo:lo + T], wprev, ybprev, kty1, jnp.int32(lo),
                                           np.float64(a2), wscale, lamp, np.float64(t2), act2,
                                           np.float64(tg), actg, zerog, last=last)
                sums2 = sums2 + out
            d22, dtyb2, dg2, ybg2, total2, yb22 = (float(v) for v in np.asarray(sums2))
            del x64, kty1, ybprev
        err2 = _graph_error(math.sqrt(d22), scale2, dual2, t2)
        dist_g = math.sqrt(dg2)
        err_g = _ratio(dist_g, x_norm) if zerog else _graph_error(dist_g, x_norm, dual_g, tg)
        e_p = max(0.0, err2, err_g)
        d_scale = max(kty1_norm, math.sqrt(dtyb2), math.sqrt(ybg2),
                      FLOOR * nu1 * y1_norm, FLOOR * nu2 * math.sqrt(yb22))
        e_d = _ratio(math.sqrt(total2), d_scale)
        # The zero pair: a dual residual of 0 at (0, 0, max(x, 0)).
        e_zero = max(_ratio(s1_norm, scale1), _ratio(scale2, scale2),
                     _ratio(math.sqrt(neg2), x_norm))
        if e_zero <= max(e_p, e_d):
            e_p, e_d = e_zero, 0.0
        finite = (nonfinite == 0 and data_finite and math.isfinite(kty1_norm)
                  and math.isfinite(dual_g))
        if not finite or math.isnan(e_p):
            e_p = math.inf
        if not finite or math.isnan(e_d):
            e_d = math.inf
        objective = gam * (fit + self.lam * tv)
        return dict(
            accuracy_criterion="relative_residuals", tolerance=float(tol),
            accepts=bool(e_p <= tol and e_d <= tol), finite=bool(finite),
            relative_primal_residual=e_p, relative_dual_residual=e_d,
            tv_block_residual=err2, nonnegative_block_residual=err_g,
            tv_primal_scale=scale2, tv_dual_scale=dual2, tv_step=t2,
            primal_block_scale=x_norm, primal_block_dual_scale=dual_g, primal_block_step=tg,
            primal_block_zero_dual=bool(zerog), data_dual_pullback_norm=kty1_norm,
            dual_residual_scale=d_scale,
            objective=objective, data_fit=fit, tv=tv, min_x=xmin, feasible=bool(xmin >= 0),
            data_dual="recovered from x (gradient of the smooth block)",
            operator_applications=dict(F=1, FT=1, D=2, DT=3),
            arithmetic="float64_residuals_float32_iterates",
            seconds=time.monotonic() - t0)
