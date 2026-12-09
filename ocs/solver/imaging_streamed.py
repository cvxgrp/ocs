"""Bounded-residency standard PDHG for the declared Fourier/TV imaging family.

Development successor, not part of the selected 0.3.7 artifact. The global
unitary FFT acts on the flattened volume. Slabs implement physical Neumann
differences, not windowed transforms. Iterates are float32. Original objective
and the existing equality-eliminated witness are assessed in float64.

Acceptance (``accuracy``, chosen at construction; the checks and their
schedule are the same under both):
* ``None`` / ``"relative_residuals"`` (the default since 0.3.9, read from
  ``DEFAULT_ACCURACY``): the relative primal and dual residuals e_p and e_d of
  criterion e-stop-res at the checked pair (x, w), in float64, operator-only and
  slab by slab (``imaging_residuals``), each at most ``tol``. No witness is
  recovered and no lower bound is claimed.
* ``"objective_gap"``: the former test, the certified gap e-stop at ``tol``
  with the equality-eliminated witness and the strongest retained lower bound.

Copied into this tree from billion_diagnosis_20261025/small/tree (sha256
8e5d16af..., the billion pass's source) with the acceptance option added.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

from .nodc_tiled import TiledEngine, choose_slab
from .nodc_witness import DEFAULTS, SOURCE, REPRESENTATION
from .imaging_residuals import ImagingResiduals
from .equilibrate import STEP_NORM_ITERS, power_norm_trace

ACCURACY_CRITERIA = ("relative_residuals", "objective_gap")
#: The criterion of ``accuracy=None``, read when a family is constructed.
DEFAULT_ACCURACY = "relative_residuals"


@dataclass(frozen=True)
class ImagingReturn:
    x: np.ndarray
    y: np.ndarray | None
    y_iterate: tuple
    iters: int
    status: str
    termination: str
    objective_gap: float
    objective_primal_value: float
    objective_lower_bound: float
    assessment: dict
    gap_history: tuple
    dual_source: str
    #: Which test awarded ``status``: "relative_residuals" (e_p, e_d of the
    #: returned (x, y_iterate) at tol; objective_gap and the lower bound are
    #: NaN) or "objective_gap" (the certified gap e-stop).
    accuracy_criterion: str = "objective_gap"


class StreamingImaging:
    """Owned solve of nonnegative FFT least squares plus isotropic TV, from zero or a supplied start.

    Only the exact no-DC, unique-frequency, real-primal family is admitted.
    The fixed steps are tau = sigma = 0.99 / nu (times the primal weight and
    its inverse), nu the power estimate of ||[F; D]||_2 from the operator's
    products (``equilibrate.STEP_NORM_ITERS`` steps, slab by slab), so
    tau*sigma*||[F;D]||^2 <= 0.99^2 up to the estimate's shortfall (at most
    0.4% where measured).  No analytic norm bound is used (Miria, 2026-12-08).
    The residual test's block norms ||F|| and ||D|| are 20-step power
    estimates, as compile estimates block norms.  This selects
    standard PDHG, not the Halpern/SMFE policy used in the lost B200 attempt.
    Stopping decisions use the criterion named by ``accuracy`` (module
    docstring), at ``tol``. Under the objective gap the certifying dual has
    the selected release's explicitly implicit representation.
    """

    def __init__(self, shape, idx, b, *, lam=.02, slab_bytes=256 << 20,
                 primal_weight=1., accuracy=None, tol=1e-3):
        criterion = DEFAULT_ACCURACY if accuracy is None else accuracy
        if not isinstance(criterion, str) or criterion not in ACCURACY_CRITERIA:
            raise ValueError(f"accuracy must be one of {ACCURACY_CRITERIA} or None, got {accuracy!r}")
        tol = float(tol)
        if not math.isfinite(tol) or tol <= 0:
            raise ValueError("positive finite tolerance required")
        self.accuracy, self.tol = criterion, tol
        self.shape = tuple(int(q) for q in shape)
        if len(self.shape) != 3 or min(self.shape) < 2:
            raise ValueError("three grid dimensions >= 2 required")
        self.n = math.prod(self.shape)
        if self.n >= 2**31:
            raise ValueError("FFT indexing requires n < 2**31")
        ii = np.asarray(idx)
        if ii.ndim != 1 or ii.dtype.kind not in 'iu' or ii.size == 0:
            raise ValueError("nonempty integer frequency vector required")
        if ii[0] <= 0 or ii[-1] >= self.n or np.any(ii[1:] <= ii[:-1]):
            raise ValueError("sorted unique frequencies excluding DC required")
        bb = np.asarray(b)
        if bb.dtype != np.float32 or bb.shape != (2 * ii.size,) or not np.isfinite(bb).all():
            raise ValueError("finite represented float32 real/imaginary data required")
        if not math.isfinite(lam) or lam <= 0:
            raise ValueError("positive finite TV weight required")
        self.idx = np.array(ii, dtype=np.int64, copy=True)
        self.b = np.array(bb, copy=True)
        self.idx.flags.writeable = self.b.flags.writeable = False
        self.k = self.idx.size
        self.lam = float(np.float32(lam))
        if not math.isfinite(primal_weight) or primal_weight <= 0:
            raise ValueError("positive finite primal weight required")
        self.primal_weight = float(primal_weight)
        D, H, W = self.shape
        # choose_slab counts float64 3-vectors, so double its byte allowance
        # for a float32 TV slab.
        self.T = choose_slab(D, H, W, 2 * int(slab_bytes))
        self.ns = D // self.T
        self._build_products()
        self.operator_norms = self._estimate_norms()
        nu = self.operator_norms["stacked"]
        base = float(np.float32(.99 / nu))
        self.tau = float(np.float32(base * self.primal_weight))
        self.sigma = float(np.float32(base / self.primal_weight))
        if (not math.isfinite(self.tau) or not math.isfinite(self.sigma)
                or min(self.tau, self.sigma) <= 0
                or nu * nu * self.tau * self.sigma >= 1.):
            raise ValueError("represented steps fail the estimated operator norm")
        self._state = self._data_device = None
        self._used = False
        self._build()
        params = dict(DEFAULTS, ball_margin=1e-7)
        self._engine = TiledEngine(self.shape, self.idx, self.lam,
                                  2 * math.sin(math.pi / (2 * max(self.shape))), params)
        self._residuals = ImagingResiduals(self.shape, self.T, self._engine, self.b, self.lam,
                                           nu_data=self.operator_norms["data"],
                                           nu_tv=self.operator_norms["tv"])

    def _build_products(self):
        """Forward and adjoint products of F and D, slab by slab, for the norm estimates.

        The same maps as the iteration's: the masked unitary FFT of the
        flattened volume (real then imaginary parts, Hermitian half spectrum)
        and its adjoint, and the unit-spacing Neumann differences with their
        adjoint, one slab and a one-plane halo at a time.
        """
        D, H, W = self.shape
        T, n, k = self.T, self.n, self.k
        slab = T * H * W

        def grad(z):
            dx = z[1:] - z[:-1]
            dy = jnp.pad(z[:T, 1:] - z[:T, :-1], ((0, 0), (0, 1), (0, 0)))
            dz = jnp.pad(z[:T, :, 1:] - z[:T, :, :-1], ((0, 0), (0, 0), (0, 1)))
            return jnp.stack((dx, dy, dz), -1)

        def adj(w, prev, last):
            vx, vy, vz = w[..., 0], w[..., 1], w[..., 2]
            if last:
                vx = vx.at[-1].set(0)
            vy = vy.at[:, -1].set(0)
            vz = vz.at[:, :, -1].set(0)
            out = jnp.concatenate((prev[None], vx[:-1]), 0) - vx
            out += jnp.pad(vy[:, :-1], ((0, 0), (1, 0), (0, 0))) - vy
            out += jnp.pad(vz[:, :, :-1], ((0, 0), (0, 0), (1, 0))) - vz
            return out

        def halo(x, start, last):
            if last:
                z = lax.dynamic_slice(x, (start,), (slab,)).reshape(T, H, W)
                return jnp.concatenate((z, z[-1:]), 0)
            return lax.dynamic_slice(x, (start,), (slab + H * W,)).reshape(T + 1, H, W)

        def f_fwd(x, idx):
            spec = jnp.fft.rfft(x, norm='ortho')
            half = jnp.minimum(idx, n - idx)
            z = spec[half]
            imag = jnp.where(idx > n // 2, -z.imag, z.imag)
            return jnp.concatenate((z.real, imag))

        def f_adj(u, idx):
            half = jnp.minimum(idx, n - idx)
            imag = jnp.where(idx > n // 2, -u[k:], u[k:])
            endpoint = (half == 0) | ((n % 2 == 0) & (half == n // 2))
            weight = jnp.where(endpoint, jnp.float32(1), jnp.float32(.5))
            s = jnp.zeros(n // 2 + 1, jnp.complex64).at[half].add((u[:k] + 1j * imag) * weight)
            return jnp.fft.irfft(s, n=n, norm='ortho')

        def d_fwd(w, x, plane, last):
            return lax.dynamic_update_slice(w, grad(halo(x, plane * H * W, last)), (plane, 0, 0, 0))

        def d_adj(out, w, plane, first, last):
            ws = lax.dynamic_slice(w, (plane, 0, 0, 0), (T, H, W, 3))
            prev = (jnp.zeros((H, W), jnp.float32) if first else
                    lax.dynamic_slice(w, (plane - 1, 0, 0, 0), (1, H, W, 1))[0, ..., 0])
            return lax.dynamic_update_slice(out, adj(ws, prev, last).reshape(-1), (plane * H * W,))

        self._f_gram = jax.jit(lambda x, idx: f_adj(f_fwd(x, idx), idx))
        self._d_fwd = jax.jit(d_fwd, static_argnames=('last',), donate_argnums=(0,))
        self._d_adj = jax.jit(d_adj, static_argnames=('first', 'last'), donate_argnums=(0,))

    def _d_gram(self, x):
        """D^T D x over the slabs: D x into a volume of 3-vectors, then D^T."""
        w = jnp.zeros((*self.shape, 3), jnp.float32)
        for s in range(self.ns):
            w = self._d_fwd(w, x, jnp.int32(s * self.T), last=s == self.ns - 1)
        out = jnp.zeros(self.n, jnp.float32)
        for s in range(self.ns):
            out = self._d_adj(out, w, jnp.int32(s * self.T), first=s == 0,
                              last=s == self.ns - 1)
        return out

    def _estimate_norms(self):
        """Power estimates of ||[F; D]||, ||F|| and ||D|| from products, float32.

        ``stacked`` takes ``STEP_NORM_ITERS`` steps (the steps); ``data`` and
        ``tv`` take 20, the block norms of the residual test, as compile's
        ``equilibrate._power_norm``. Every start is ``normal(PRNGKey(0))``.
        """
        idx = jnp.asarray(self.idx.astype(np.int32))
        v0 = jax.random.normal(jax.random.PRNGKey(0), (self.n,), jnp.float32)
        stacked = power_norm_trace(lambda v: self._f_gram(v, idx) + self._d_gram(v), v0,
                                   (STEP_NORM_ITERS,))[STEP_NORM_ITERS]
        data = power_norm_trace(lambda v: self._f_gram(v, idx), v0, (20,))[20]
        tv = power_norm_trace(self._d_gram, v0, (20,))[20]
        norms = dict(stacked=stacked, data=data, tv=tv, stacked_iters=STEP_NORM_ITERS,
                     block_iters=20, source="power estimates from forward and adjoint products")
        if not all(math.isfinite(norms[key]) and norms[key] > 0 for key in ("stacked", "data", "tv")):
            raise ValueError(f"the power estimates of the operator norms are not positive: {norms}")
        return norms

    def _build(self):
        D, H, W = self.shape
        T, n, k = self.T, self.n, self.k
        slab = T * H * W
        tau, sigma, lam = self.tau, self.sigma, self.lam

        def grad(z):
            dx = z[1:] - z[:-1]
            dy = jnp.pad(z[:T, 1:] - z[:T, :-1], ((0, 0), (0, 1), (0, 0)))
            dz = jnp.pad(z[:T, :, 1:] - z[:T, :, :-1], ((0, 0), (0, 0), (0, 1)))
            return jnp.stack((dx, dy, dz), -1)

        def adj(w, prev, last):
            vx, vy, vz = w[..., 0], w[..., 1], w[..., 2]
            if last:
                vx = vx.at[-1].set(0)
            vy = vy.at[:, -1].set(0)
            vz = vz.at[:, :, -1].set(0)
            out = jnp.concatenate((prev[None], vx[:-1]), 0) - vx
            out += jnp.pad(vy[:, :-1], ((0, 0), (1, 0), (0, 0))) - vy
            out += jnp.pad(vz[:, :, :-1], ((0, 0), (0, 0), (1, 0))) - vz
            return out

        def halo(x, start, last):
            if last:
                z = lax.dynamic_slice(x, (start,), (slab,)).reshape(T, H, W)
                return jnp.concatenate((z, z[-1:]), 0)
            return lax.dynamic_slice(x, (start,), (slab + H * W,)).reshape(T + 1, H, W)

        # Real primal: keep only the Hermitian half spectrum. This is the
        # same global flattened transform, with qualified float32 rounding.
        self.fft = jax.jit(lambda x: jnp.fft.rfft(x, norm='ortho'))

        def dual_data(u, spec, idx, b):
            half = jnp.minimum(idx, n - idx)
            z = spec[half]
            imag = jnp.where(idx > n // 2, -z.imag, z.imag)
            fx = jnp.concatenate((z.real, imag))
            return (u + sigma * (fx - b)) / (1 + sigma)
        self.dual_data = jax.jit(dual_data, donate_argnums=(0,))

        def data_adjoint(u, idx):
            half = jnp.minimum(idx, n - idx)
            imag = jnp.where(idx > n // 2, -u[k:], u[k:])
            endpoint = (half == 0) | ((n % 2 == 0) & (half == n // 2))
            weight = jnp.where(endpoint, jnp.float32(1), jnp.float32(.5))
            s = jnp.zeros(n // 2 + 1, jnp.complex64).at[half].add(
                (u[:k] + 1j * imag) * weight)
            return jnp.fft.irfft(s, n=n, norm='ortho')
        self.data_adjoint = jax.jit(data_adjoint)

        def dual_tv(w, xb, plane, last):
            start = plane * H * W
            ws = lax.dynamic_slice(w, (plane, 0, 0, 0), (T, H, W, 3))
            v = ws + sigma * grad(halo(xb, start, last))
            r = jnp.sqrt(jnp.sum(v * v, axis=-1))
            v *= jnp.minimum(1., lam / jnp.maximum(r, jnp.finfo(jnp.float32).tiny))[..., None]
            return lax.dynamic_update_slice(w, v, (plane, 0, 0, 0))
        self.dual_tv = jax.jit(dual_tv, static_argnames=('last',), donate_argnums=(0,))

        def primal(x, xb, w, ftu, plane, first, last):
            start = plane * H * W
            xs = lax.dynamic_slice(x, (start,), (slab,)).reshape(T, H, W)
            ws = lax.dynamic_slice(w, (plane, 0, 0, 0), (T, H, W, 3))
            prev = (jnp.zeros((H, W), jnp.float32) if first else
                    lax.dynamic_slice(w, (plane - 1, 0, 0, 0), (1, H, W, 1))[0, ..., 0])
            g = lax.dynamic_slice(ftu, (start,), (slab,)).reshape(T, H, W) + adj(ws, prev, last)
            xn = jnp.maximum(xs - tau * g, 0.)
            xbn = 2 * xn - xs
            return (lax.dynamic_update_slice(x, xn.reshape(-1), (start,)),
                    lax.dynamic_update_slice(xb, xbn.reshape(-1), (start,)))
        self.primal = jax.jit(primal, static_argnames=('first', 'last'), donate_argnums=(0, 1))
        self.tv_value = jax.jit(lambda z: jnp.linalg.norm(grad(z), axis=-1).sum())

    def upload(self, state=None):
        if self._state is not None:
            raise RuntimeError("state is already resident")
        if state is None:
            state = (np.zeros(self.n, np.float32), np.zeros(self.n, np.float32),
                     np.zeros(2 * self.k, np.float32), np.zeros((*self.shape, 3), np.float32))
        expected = ((self.n,), (self.n,), (2 * self.k,), (*self.shape, 3))
        if len(state) != 4 or any(np.shape(v) != sh or np.asarray(v).dtype != np.float32
                                  for v, sh in zip(state, expected)):
            raise ValueError("wrong continuation layout or precision")
        self._state = tuple(jnp.array(v, copy=True) for v in state)
        self._data_device = (jnp.asarray(self.idx.astype(np.int32)), jnp.asarray(self.b))
        jax.block_until_ready((self._state, self._data_device))

    def advance(self, steps):
        if self._state is None or int(steps) != steps or steps < 0:
            raise ValueError("resident state and a nonnegative integer budget required")
        x, xb, u, w = self._state
        idx, b = self._data_device
        for _ in range(int(steps)):
            spec = self.fft(xb)
            u = self.dual_data(u, spec, idx, b)
            jax.block_until_ready(u)
            del spec
            for s in range(self.ns):
                w = self.dual_tv(w, xb, jnp.int32(s * self.T), last=s == self.ns - 1)
            ftu = self.data_adjoint(u, idx)
            # Attribute FFT failure at its own completed phase, before any
            # primal donation. This does not change its numerical values.
            jax.block_until_ready(ftu)
            for s in range(self.ns):
                x, xb = self.primal(x, xb, w, ftu, jnp.int32(s * self.T),
                                     first=s == 0, last=s == self.ns - 1)
            jax.block_until_ready((x, xb, u, w))
            del ftu
        self._state = (x, xb, u, w)

    def freeze(self):
        if self._state is None:
            raise RuntimeError("no resident state")
        # Retained continuation owns ordinary NumPy storage. Do not retain
        # JAX's cached host views after releasing the device generation.
        host = tuple(np.array(jax.device_get(v), copy=True) for v in self._state)
        for v in (*self._state, *self._data_device):
            v.delete()
        self._state = self._data_device = None
        return host

    def objective(self, x):
        x = np.asarray(x)
        if x.shape != (self.n,) or not np.isfinite(x).all():
            raise ValueError("invalid primal")
        with jax.enable_x64():
            eng = self._engine
            xj = jnp.asarray(x, dtype=jnp.float64)
            fx = eng.F_host(xj)
            # Chunked host products avoid full extra data-size temporaries.
            fit = 0.
            for s in range(0, self.b.size, 1 << 20):
                r = fx[s:s+(1 << 20)] - self.b[s:s+(1 << 20)].astype(np.float64)
                fit += .5 * float(r @ r)
            del fx
            tv = 0.
            # Separate geometry uses the iteration slab width, not eng.T.
            xx = x.reshape(self.shape)
            for s in range(self.ns):
                lo = s * self.T
                zs = xx[lo:lo+self.T].astype(np.float64)
                nxt = zs[-1:] if s == self.ns - 1 else xx[lo+self.T:lo+self.T+1].astype(np.float64)
                tv += float(self.tv_value(jnp.asarray(np.concatenate((zs, nxt), 0))))
            del xj
        value = fit + self.lam * tv
        return dict(objective=value, data_fit=fit, tv=tv, min_x=float(x.min()),
                    feasible=bool(x.min() >= 0), arithmetic='float64_assessment_float32_data')

    def assess(self, state, *, supplied=None):
        """Complete original-model check. Supplied mode never improves a witness."""
        if self._state is not None:
            raise RuntimeError("park iteration buffers before assessment")
        x, _, u, w = state
        t0 = time.monotonic()
        primal = self.objective(x)
        b64 = self.b.astype(np.float64)
        with jax.enable_x64():
            if supplied is None:
                dual = np.empty(2 * self.k + 3 * self.n, np.float64)
                us, cert = self._engine.improve(x, u, w.reshape(-1), b64,
                    int(DEFAULTS['admm_iters']), dual[2*self.k:])
                dual[:2*self.k] = us
            else:
                dual = np.asarray(supplied)
                if dual.dtype != np.float64 or dual.shape != (2*self.k+3*self.n,):
                    raise ValueError("wrong supplied witness")
                cert = self._engine.certify(dual[:2*self.k], dual[2*self.k:], b64)
        j, d = primal['objective'], cert['d_lower']
        scale = max(abs(j), abs(d))
        gap = (j - d) / (scale if scale > 0 else 1.)
        from ..model.compile import _gap_accepts
        accepts = _gap_accepts(cert['valid'], primal['feasible'] and math.isfinite(j),
                               gap, 0. if primal['feasible'] else float('inf'), j, self.tol)
        return dict(primal=primal, certificate=cert, gap=gap, accepts=bool(accepts),
                    source=SOURCE, representation=REPRESENTATION, recover=supplied is None,
                    seconds=time.monotonic()-t0, work=dict(self._engine.stats)), dual

    def residual_report(self, state, **scales):
        """e-stop-res at the checked pair: x = state[0], TV dual w = state[3].

        The data dual is recovered from x (``imaging_residuals``), so the
        report depends on (x, w) and the data alone. ``scales`` are the
        invariance test's alpha_1, alpha_2, gamma (1 for this family).
        """
        if self._state is not None:
            raise RuntimeError("park iteration buffers before assessment")
        x, w = state[0], state[3]
        return self._residuals.evaluate(x, w, tol=self.tol, **scales)

    def _point_report(self, candidate):
        """One check of the selected criterion: (report, certifying dual or None)."""
        if self.accuracy == "relative_residuals":
            return self.residual_report(candidate), None
        return self.assess(candidate)

    def _imaging_return(self, x, dual, y_iterate, iters, report, termination, history):
        if self.accuracy == "relative_residuals":
            return ImagingReturn(x, None, y_iterate, iters,
                'solved' if report['accepts'] else 'inaccurate', termination,
                float('nan'), report['objective'], float('nan'), report, history, 'iterate',
                accuracy_criterion='relative_residuals')
        return ImagingReturn(x, dual if report['certificate']['valid'] else None, y_iterate,
            iters, 'solved' if report['accepts'] else 'inaccurate', termination,
            report['gap'], report['primal']['objective'], report['certificate']['d_lower'],
            report, history, 'certifying' if report['certificate']['valid'] else 'none')

    def solve(self, *, max_updates=100000, seconds=10800, observer=None, x0=None):
        """One invocation from zero or from a supplied primal start.

        ``x0``, when given, is the starting primal: a finite float32 vector of
        the volume's ``n`` entries (any real dtype is cast), used for both the
        iterate and its extrapolation, with zero duals, as a measurement-derived
        start.  Without it the start is zero.  Checks at 0,100,300,700,... and
        at the update ceiling. A wall deadline ends admission of new 100-update
        units; the current completed state is assessed and returned. The
        external supervisor bounds checking too.
        """
        if self._used or self._state is not None:
            raise RuntimeError("family invocation is consumed")
        if max_updates < 0 or seconds <= 0:
            raise ValueError("invalid budget")
        start = None
        if x0 is not None:
            xs = np.asarray(x0)
            if xs.shape != (self.n,) or xs.dtype.kind not in "fiu" or not np.isfinite(xs).all():
                raise ValueError(f"x0 must be a finite real vector of {self.n} entries")
            xs = np.array(xs, dtype=np.float32, copy=True)
            start = (xs, xs.copy(), np.zeros(2 * self.k, np.float32), np.zeros((*self.shape, 3), np.float32))
        self.start = "supplied" if start is not None else "zero"
        self._used = True
        t0 = time.monotonic()
        self.upload(start)
        state = self.freeze()
        done, segment, strongest, history = 0, 100, None, []
        termination = 'iteration_limit'
        gap = self.accuracy == "objective_gap"
        while True:
            report, dual = self._point_report(state)
            if gap and strongest is not None and (not report['certificate']['valid'] or
                    strongest[0]['certificate']['d_lower'] > report['certificate']['d_lower']):
                # The saved witness belongs to the same immutable model/data.
                report, dual = self.assess(state, supplied=strongest[1])
                report['retained_previous_lower'] = True
            if gap and report['certificate']['valid']:
                strongest = (report, dual)
            history.append(dict(iterations=done, **{k:v for k,v in report.items() if k != 'work'}))
            if observer is not None:
                observer(done, state, dual, report)
            if report['accepts']:
                termination = 'criterion'
                break
            if done >= max_updates or time.monotonic()-t0 >= seconds:
                termination = 'iteration_limit' if done >= max_updates else 'time_budget'
                break
            target = min(max_updates, done + segment)
            self.upload(state)
            del state
            while done < target and time.monotonic()-t0 < seconds:
                count = min(100, target - done)
                self.advance(count)
                done += count
            state = self.freeze()
            segment *= 2
        x, _, u, w = state
        return self._imaging_return(x, dual, (u, w), done, report, termination, tuple(history))
