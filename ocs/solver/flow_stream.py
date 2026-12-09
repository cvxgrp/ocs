"""The streamed flow variant: OCS for the weighted-log multicommodity flow (0.3.9).

The problem (Zhang and Boyd's weighted-log network flow) is

    minimize   -sum_{i != j} w_ij log T_ij
    subject to G >= 0,  G 1 <= c,  T = traffic(G),

with x = vec(G), G in R^{m x n} (arcs x destinations).  This module runs the iteration that
OCS compiles for that family with

    adaptive_omega=True, equilibrate="scalar", operator_norm="power", dual_routes=[],
    accuracy="relative_residuals", block=100, dual start y0 = -1, primal start x0 = 0,

in passes over blocks of arcs, so that no full-size temporary exists and the flow can live
in GPU or host memory.  The steps, start, primal-weight rule, proximal operators and stopping
test are OCS's; only the evaluation order differs.

    tau = sigma = 0.99 / nu_step,  nu_step = the power estimate of ||K||_2 from products
                                  (equilibrate.STEP_NORM_ITERS steps, power_norm_chunked)
    x_hat = Pi_C(x - (tau/omega) K^T y)                      capped simplex, per arc row
    y_hat = prox_{(sigma omega) f*}(y + sigma omega K (2 x_hat - x))   log utility
    (x, y) <- (x, y) + rho ((x_hat, y_hat) - (x, y))

rho = 1 (the default since 0.3.9) is the plain PDHG step, x_hat itself; rho = 1.9 is the
over-relaxed step of earlier releases.  ``omega_freeze`` (default None) stops the weight
update after that many blocks.  ``ocs.variants.FlowKernel`` is this iteration with the primal
pass fused into one GPU kernel.
    every 100 iterations: omega <- sqrt(omega ||dy||/||dx||) in the coordinates
    tau^(-1/2) x, sigma^(-1/2) y (skipped below 1e-5), then the residual test at
    (x_hat, y_hat): e-stop-res of make_pair_residual_components, no guards (neither
    block is an indicator in domain_checks), with the log utility's domain guard.

Arc blocks fit the structure: the capped-simplex prox is separable over arcs, K^T y for
a block of arcs is Q[tail] - Q[head] (rows of the n x n dual), and K x accumulates over
blocks by scatter-adds into an n x n array.  K is applied by gathers and scatter-adds only
(matvec/rmatvec); it is never formed.

Duals are kept in "Q form": an n x n array with a zero diagonal whose entry [j, i], j != i,
is the pair (i, j) of OCS's vector (offdiag order of mcf_log_common.offdiag).

release_20261106 (family 6 job copy, from 333a1342).  The stopping test is now the release
tree's, in place of the hand-written copy of the former scales (dual_scale = ||y||,
D = max(||K^T ybar||, ||ybar_g||)):
  * the residual arm (criterion="relative_residuals") evaluates the formula of the docstring of
    ocs.solver.stopping.make_pair_residual_components with theta = stopping.FLOOR (read from the
    tree), nu = ||K||_2 estimated as compile does (equilibrate._power_norm's 20 power steps from
    its start, reproduced by arc blocks in power_norm_chunked), and the log utility's domain test;
  * the certified-gap arm (criterion="objective_gap") evaluates the objective at x_hat and the
    Fenchel dual bound at y_hat, keeps the strongest bound, checks on the tree's schedule
    (compile._check_schedule) and accepts with the tree's predicate (compile._gap_accepts).
The iteration, the proximal operators and the weight rule are unchanged.
"""
from __future__ import annotations

import math
import time

import numpy as np
import jax
import jax.numpy as jnp

from ..prox.library import CappedSimplex, LogUtility
from .stopping import FLOOR
from .equilibrate import STEP_NORM_ITERS
from ..model.compile import _check_schedule, _gap_accepts


def to_q(v, n):
    Q = np.zeros(n * n, v.dtype)
    Q[1:].reshape(n - 1, n + 1)[:, :-1] = v.reshape(n - 1, n)
    return Q.reshape(n, n)


def from_q(Q):
    n = Q.shape[0]
    return Q.reshape(-1)[1:].reshape(n - 1, n + 1)[:, :-1].reshape(-1)


def _capped(caps, n):
    """OCS's CappedSimplex with traced caps (its prox is used unchanged)."""
    blk = object.__new__(CappedSimplex)
    blk.caps, blk.group, blk.dim = caps, n, caps.shape[0] * n
    return blk


def _logu(W):
    """OCS's LogUtility with traced weights (its prox and conj_prox are used unchanged)."""
    blk = object.__new__(LogUtility)
    blk.w = W
    return blk


def _offdiag_mask(n):
    i = jnp.arange(n)
    return i[:, None] != i[None, :]


def _ratio(num, den):
    """stopping.relative_ratio on host scalars."""
    if not (math.isfinite(num) and math.isfinite(den)):
        return math.inf
    if den > 0:
        return num / den
    return 0.0 if num == 0 else math.inf


def power_norm_chunked(n, tail, head, *, iters=20, seed=0, block_bytes=1 << 30):
    """||K||_2 of the traffic map as compile estimates it (release_20261106).

    compile passes block_norms = (equilibrate._power_norm(op.matvec, op.rmatvec, N),) for the
    log-utility block: v0 = normal(PRNGKey(seed), (N,)) / ||.||, then iters steps of
    w = K^T K v, s = ||w||, v = w / s, and the estimate sqrt(s).  This is that computation in
    the instance's own arc and node order (the harness's Traffic layout, x = vec(G), G m x n),
    with K v accumulated over arc blocks and K^T applied by row gathers, so only v and n x n
    arrays are held.  Sums are reduced in another order, so the value agrees with compile's to
    rounding."""
    tail = np.asarray(tail); head = np.asarray(head)
    m = int(tail.size)
    N = m * n
    rows = max(1, block_bytes // (4 * n))
    ranges = [(a, min(a + rows, m)) for a in range(0, m, rows)]
    tl = [jnp.asarray(tail[a:b], jnp.int32) for a, b in ranges]
    hd = [jnp.asarray(head[a:b], jnp.int32) for a, b in ranges]
    off = _offdiag_mask(n)
    v = jax.random.normal(jax.random.PRNGKey(seed), (N,), jnp.float32)
    v = jax.jit(lambda v: (v / (jnp.linalg.norm(v) + 1e-30)).reshape(m, n), donate_argnums=0)(v)

    @jax.jit
    def scatter(P, v, start, t, h):
        d = jax.lax.dynamic_slice_in_dim(v, start, t.shape[0], axis=0)
        return P.at[t].add(d).at[h].add(-d)

    @jax.jit
    def sq_rows(Q, t, h):
        w = Q[t] - Q[h]
        return jnp.sum(w * w)

    def _write_rows(v, Q, start, t, h, s):
        return jax.lax.dynamic_update_slice_in_dim(v, (Q[t] - Q[h]) / s, start, axis=0)
    write_rows = jax.jit(_write_rows, donate_argnums=0)
    s = 1.0
    for _ in range(iters):
        P = jnp.zeros((n, n), jnp.float32)
        for (a, _b), t, h in zip(ranges, tl, hd):
            P = scatter(P, v, a, t, h)
        Q = jnp.where(off, P, 0.0)                   # K v with the diagonal (no pair) removed
        del P
        ss = 0.0
        for t, h in zip(tl, hd):
            ss += float(sq_rows(Q, t, h))
        s = math.sqrt(ss) + 1e-30
        sj = jnp.float32(s)
        for (a, _b), t, h in zip(ranges, tl, hd):
            v = write_rows(v, Q, a, t, h, sj)
        del Q
    del v
    return float(np.float32(math.sqrt(s)))


class StreamedFlow:
    """One instance.  ``resident_blocks``: how many arc blocks of x stay in GPU memory; the
    rest live in host memory and pass through the GPU every iteration.  ``aux``: where the
    two full-size arrays the 100-iteration block needs (x at its start, for the weight, and
    x_hat at its end, for the check) are kept, "device" or "host"."""

    def __init__(self, n, tail, head, caps, w_offdiag, *, dtype="float64", block_rows=None,
                 block_bytes=1 << 30, resident_blocks=None, aux="host", rho=1.0, block=100,
                 nu=None, criterion="relative_residuals", gap_schedule="tree",
                 omega_freeze=None, omega_max_factor=None, step_norm=None):
        # nu: ||K||_2 for the floor of the residual test (power_norm_chunked on the instance's
        # own labels, as compile estimates it; computed here when None); criterion:
        # "relative_residuals" or "objective_gap".  omega_freeze: stop the weight update after
        # that many blocks (None: never); omega_max_factor: limit its change per block.
        # step_norm: the power estimate of ||K||_2 behind the steps (computed here when None,
        # with power_norm_chunked's own block size, so it does not depend on block_bytes).
        if criterion not in ("relative_residuals", "objective_gap"):
            raise ValueError("criterion must be 'relative_residuals' or 'objective_gap'")
        if not 0.0 < float(rho) < 2.0:
            raise ValueError("rho must lie strictly between zero and two")
        if omega_freeze is not None and (isinstance(omega_freeze, bool) or int(omega_freeze) != omega_freeze
                                         or omega_freeze < 0):
            raise ValueError("omega_freeze must be a nonnegative integer or None")
        if nu is None:
            nu = power_norm_chunked(n, tail, head)
        if not (math.isfinite(nu) and nu > 0):
            raise ValueError("nu = ||K||_2 must be finite and positive")
        self.omega_freeze = None if omega_freeze is None else int(omega_freeze)
        self.omega_max_factor = omega_max_factor
        if gap_schedule not in ("tree", "every"):
            raise ValueError("gap_schedule must be 'tree' or 'every'")
        self.nu, self.criterion, self.gap_schedule = float(nu), criterion, gap_schedule
        self.n = n = int(n)
        self.dt = jnp.float64 if dtype == "float64" else jnp.float32
        self.np_dt = np.float64 if dtype == "float64" else np.float32
        m = int(tail.size)
        self.m = m
        item = np.dtype(self.np_dt).itemsize
        if block_rows is None:
            block_rows = max(1, block_bytes // (n * item))
        nb = -(-m // block_rows)
        mb = -(-m // nb)
        self.nb, self.mb = nb, mb
        pad = nb * mb - m
        # Padded arcs have tail = head = 0 and cap 0: they carry no flow and add nothing.
        tl = np.concatenate([np.asarray(tail, np.int32), np.zeros(pad, np.int32)])
        hd = np.concatenate([np.asarray(head, np.int32), np.zeros(pad, np.int32)])
        cp = np.concatenate([np.asarray(caps, np.float32).astype(self.np_dt), np.zeros(pad, self.np_dt)])
        self.tl = [jnp.asarray(tl[b * mb:(b + 1) * mb]) for b in range(nb)]
        self.hd = [jnp.asarray(hd[b * mb:(b + 1) * mb]) for b in range(nb)]
        self.cp = [jnp.asarray(cp[b * mb:(b + 1) * mb]) for b in range(nb)]
        W = to_q(np.asarray(w_offdiag, np.float32), n)
        self.w_total = float(np.sum(np.asarray(w_offdiag, np.float32), dtype=np.float64))
        np.fill_diagonal(W, 1.0)                      # diagonal is masked; any positive value
        # Stored in float32, the precision of the weights OCS receives; every product with
        # a float64 iterate promotes, so the values are those of a float64 copy (v2 memory).
        self.W = jnp.asarray(W)
        # Steps from products (Miria, 2026-12-08: no analytic norm on the variants): the power
        # estimate of ||K||_2 with STEP_NORM_ITERS steps, a lower bound within 0.4% on the
        # operators measured, where the 20 steps of nu fall up to 0.9% short.  The degree
        # bound sqrt(2 d_max) used before read the graph and sat about 30% above ||K||.
        self.step_norm = (power_norm_chunked(n, tail, head, iters=STEP_NORM_ITERS)
                          if step_norm is None else float(step_norm))
        if not (math.isfinite(self.step_norm) and self.step_norm > 0):
            raise ValueError("the power estimate of ||K||_2 must be finite and positive")
        self.tau = self.sigma = 0.99 / self.step_norm
        if dtype != "float64":
            self.tau = self.sigma = float(np.float32(self.tau))
        self.resident = nb if resident_blocks is None else int(min(nb, resident_blocks))
        self.aux = aux
        self.rho, self.block = rho, block
        self._build()

    # ---- jitted pieces ---------------------------------------------------------------
    def _build(self):
        n, rho, dt = self.n, self.rho, self.dt

        def kt(Q, tl, hd):
            return Q[tl] - Q[hd]

        def scatter(P, tl, hd, d):
            return P.at[tl].add(d).at[hd].add(-d)

        def step(xr, Q, P, tl, hd, caps, tw):
            xh = _capped(caps, n).prox(xr - tw * kt(Q, tl, hd), tw)
            P = scatter(P, tl, hd, 2.0 * xh - xr)
            return xr + rho * (xh - xr), P

        def step_last(xr, Q, P, tl, hd, caps, tw):
            xh = _capped(caps, n).prox(xr - tw * kt(Q, tl, hd), tw)
            P = scatter(P, tl, hd, 2.0 * xh - xr)
            return xr + rho * (xh - xr), P, xh

        def dual_last(yr, P, W, sw):
            off = _offdiag_mask(n)
            yh = _logu(W).conj_prox(yr + sw * P, sw)
            yh = jnp.where(off, yh, 0.0)
            return yr + rho * (yh - yr), yh, jnp.zeros_like(P)

        def dual(yr, P, W, sw):
            ynew, _yh, Pz = dual_last(yr, P, W, sw)
            return ynew, Pz

        def sq(a):
            return jnp.sum(a * a)

        def dx2(xr, xs):
            return sq(xr - xs)

        def dy2(yr, ys):
            return sq(yr - ys)

        # ---- residual (stopping.make_pair_residual_components, evaluated by blocks) ----
        def pass_a(xh, Qh, Ph, tl, hd, caps):
            Ph = scatter(Ph, tl, hd, xh)
            k = kt(Qh, tl, hd)
            # For the certified gap: sigma_C(-K^T y) of the capped simplex over these arcs,
            # and the row sums and signs of x_hat for its feasibility (release_20261106).
            support = jnp.sum(caps * jnp.maximum(jnp.max(-k, axis=1), 0.0))
            safe = jnp.where(caps > 0, caps, 1.0)
            over = jnp.max(jnp.where(caps > 0, (jnp.sum(xh, axis=1) - caps) / safe, 0.0))
            return (Ph, sq(xh), sq(k), jnp.all(jnp.isfinite(xh)), support, over,
                    jnp.min(xh), jnp.max(jnp.abs(xh)))

        def norm_y(yh):
            return jnp.sqrt(sq(yh))

        def log_pair(Ph, yh, W, dual_scale):
            # dual_scale = max(||y||, theta C / nu), the floor of the release (computed by the caller)
            off = _offdiag_mask(n)
            s = jnp.where(off, Ph, 0.0)                       # K x_hat (offset l = 0)
            scale = jnp.sqrt(sq(s))
            active = (scale > 0) & (dual_scale > 0)
            step = jnp.where(active, scale / jnp.where(dual_scale > 0, dual_scale, 1.0), 1.0)
            lu = _logu(W)
            zbar = jnp.where(off, lu.prox(s + step * yh, step), 0.0)
            distance = jnp.sqrt(sq(s - zbar))
            ybar = jnp.where(off, jnp.where(active, yh + (s - zbar) / step, yh), 0.0)
            error = jnp.where(active, distance / jnp.where(scale > 0, scale, 1.0),
                              jnp.where(distance == 0, 0.0, jnp.inf))
            valid = (jnp.isfinite(scale) & jnp.isfinite(dual_scale) & jnp.isfinite(step)
                     & (step > 0) & jnp.isfinite(distance))
            error = jnp.where(valid, error, jnp.inf)
            in_domain = jnp.all(jnp.where(off, jnp.isfinite(s) & (s > 0), True))
            error = jnp.where(in_domain, error, jnp.inf)
            tmin = jnp.min(jnp.where(off, s, jnp.inf))
            nonpos = jnp.sum(off & (s <= 0))
            # The objective at x_hat (LogUtility.value of K x_hat) and f*(y_hat) (conj_value).
            objective = jnp.where(in_domain, -jnp.sum(jnp.where(off, W * jnp.log(jnp.where(s > 0, s, 1.0)), 0.0)),
                                  jnp.inf)
            y_neg = jnp.all(jnp.where(off, jnp.isfinite(yh) & (yh < 0), True))
            conj = jnp.where(y_neg, -jnp.sum(jnp.where(off, W * (1.0 + jnp.log(jnp.where(yh < 0, -yh, 1.0) / W)), 0.0)),
                             jnp.inf)
            return (ybar, error, in_domain, tmin, nonpos, scale,
                    jnp.all(jnp.isfinite(yh)), step, active, sq(ybar), objective, conj)

        def anchor_rows(W, rows, step, active):
            # Rows of the data reference subgradient (l = 0), formed from the gathered weight
            # rows by the same elementwise formula as a full anchor array (v2 memory); it is
            # used only through the finiteness test.
            Wr = W[rows]
            off = jnp.arange(n)[None, :] != rows[:, None]
            lu = _logu(Wr)
            return jnp.where(off & active, (0.0 - lu.prox(jnp.zeros(Wr.shape, step.dtype), step)) / step, 0.0)

        def pass_b(xh, Qh, Qbar, W, tl, hd, caps, step_g, active_g, step_l, active_l):
            k = kt(Qh, tl, hd)
            zbar = _capped(caps, n).prox(xh + step_g * (-k), step_g)
            y_g = -k
            ybar_g = jnp.where(active_g, y_g + (xh - zbar) / step_g, y_g)
            kb = kt(Qbar, tl, hd)
            ka = anchor_rows(W, tl, step_l, active_l) - anchor_rows(W, hd, step_l, active_l)
            return (sq(xh - zbar), sq(kb), sq(ybar_g), sq(kb + ybar_g), sq(ka))

        self._step = jax.jit(step, donate_argnums=(0, 2))
        self._step_last = jax.jit(step_last, donate_argnums=(0, 2))
        self._dual = jax.jit(dual, donate_argnums=(0, 1))
        self._dual_last = jax.jit(dual_last, donate_argnums=(0, 1))
        self._dx2 = jax.jit(dx2)
        self._dy2 = jax.jit(dy2)
        self._pass_a = jax.jit(pass_a, donate_argnums=(2,))
        self._norm_y = jax.jit(norm_y)
        self._log_pair = jax.jit(log_pair)
        self._pass_b = jax.jit(pass_b)

    # ---- helpers -------------------------------------------------------------------
    def _zeros_block(self):
        return jnp.zeros((self.mb, self.n), self.dt)

    def _get(self, store, b):
        a = store[b]
        return a if isinstance(a, jax.Array) else jax.device_put(a)

    def _keep(self, a, where, copy=False):
        # copy=True for a block that a later step donates (the start-of-block x)
        if where == "device":
            return jnp.array(a, copy=True) if copy else a
        return np.asarray(a)

    def residual(self, xh, yh):
        """Both criteria at (x_hat, y_hat); xh is a list of arc blocks.

        The relative residuals are those of the release's make_pair_residual_components
        docstring, with one dual block (the log utility, nu = self.nu), the primal block
        (nu = 1, dual -(K^T y + c)) and no linear cost (c = 0):

            C = max(nu ||y||, ||K^T y||),  Y = max(||y||, theta C / nu),  Y_g = max(||K^T y||, theta C),
            D = max(||K^T ybar||, theta nu ||ybar||, ||ybar_g||),

        with the domain test of the log utility.  The zero pair does not apply (the log utility
        has no minimizer).  The certified gap is (J(x_hat) - L) / max(|J|, |L|), with L the
        strongest Fenchel dual bound -sigma_C(-K^T y) - f*(y) so far (kept by the solve)."""
        n, nb = self.n, self.nb
        Ph = jnp.zeros((n, n), self.dt)
        nx2 = nk2 = support = 0.0
        over, xmin, xmax = -math.inf, math.inf, 0.0
        finite_x = True
        for b in range(nb):
            (Ph, a2, k2, fin, sp, ov, mn, mx) = self._pass_a(self._get(xh, b), yh, Ph, self.tl[b],
                                                             self.hd[b], self.cp[b])
            nx2 += float(a2); nk2 += float(k2); finite_x &= bool(fin); support += float(sp)
            over = max(over, float(ov)); xmin = min(xmin, float(mn)); xmax = max(xmax, float(mx))
        nu = self.nu
        norm_y = float(self._norm_y(yh))
        pullback_scale = math.sqrt(nk2)
        step_scale = max(0.0, nu * norm_y, pullback_scale)          # C (cost 0)
        dscale = max(norm_y, FLOOR * step_scale / nu)               # Y of the log block
        (ybar, err_log, in_dom, tmin, nonpos, scale, finite_y, step_l, active_l, nybar2,
         objective, conj) = self._log_pair(Ph, yh, self.W, jnp.asarray(dscale, self.dt))
        del Ph
        err_log = float(err_log)
        scale_x = math.sqrt(nx2)
        g_dual_scale = max(pullback_scale, 0.0, FLOOR * step_scale)  # Y of the primal block
        active_g = scale_x > 0 and g_dual_scale > 0
        step_g = scale_x / g_dual_scale if active_g else 1.0
        d2 = kb2 = yg2 = t2 = r2 = 0.0
        sg = jnp.asarray(step_g, self.dt)
        ag = jnp.asarray(active_g)
        for b in range(nb):
            a, kb, yg, tt, rr = self._pass_b(self._get(xh, b), yh, ybar, self.W, self.tl[b],
                                             self.hd[b], self.cp[b], sg, ag, step_l, active_l)
            d2 += float(a); kb2 += float(kb); yg2 += float(yg); t2 += float(tt); r2 += float(rr)
        distance_g = math.sqrt(d2)
        if active_g:
            err_g = _ratio(distance_g, scale_x)
        else:
            err_g = 0.0 if distance_g == 0 else math.inf
        valid_g = (math.isfinite(scale_x) and math.isfinite(g_dual_scale) and step_g > 0
                   and math.isfinite(step_g) and math.isfinite(distance_g))
        if not valid_g:
            err_g = math.inf
        e_p = max(0.0, err_log, err_g)
        d_terms = (math.sqrt(kb2), 0.0, FLOOR * nu * math.sqrt(float(nybar2)), math.sqrt(yg2))
        d_scale = max(d_terms)
        e_d = _ratio(math.sqrt(t2), d_scale)
        if not bool(in_dom):
            e_p = math.inf                                          # the domain test
        reference_scale = math.sqrt(r2)
        stationarity_scale = max(pullback_scale, reference_scale, 0.0)
        finite = finite_x and bool(finite_y) and math.isfinite(stationarity_scale)
        r_p = e_p if (finite and not math.isnan(e_p)) else math.inf
        r_d = e_d if (finite and not math.isnan(e_d)) else math.inf
        objective, conj = float(objective), float(conj)
        # The Fenchel bound at y_hat, and at y_hat scaled along its own ray: with S = sigma_C(-K^T y)
        # and W = sum w, D(t y) = -t S - f*(y) + W log t is largest at t = W / S.  Every t > 0 gives
        # a dual point inside dom f*, so both are certified lower bounds; the larger is kept.
        lower_raw = -support - conj if math.isfinite(conj) else -math.inf
        lower = lower_raw
        if math.isfinite(conj) and support > 0:
            t = self.w_total / support
            lower = max(lower_raw, -t * support - conj + self.w_total * math.log(t))
        infeas = max(0.0, over, -xmin / xmax if xmax > 0 else (0.0 if xmin >= 0 else math.inf))
        return dict(residual=max(r_p, r_d), r_primal=r_p, r_dual=r_d, error_log=err_log,
                    error_capped=err_g, in_domain=bool(in_dom), T_min=float(tmin),
                    T_nonpositive=int(nonpos), finite=finite,
                    floor_log=bool(FLOOR * step_scale / nu > norm_y),
                    floor_primal=bool(FLOOR * step_scale > pullback_scale),
                    floor_dual=bool(d_terms[2] >= max(d_terms[0], d_terms[3]) and d_terms[2] > 0),
                    objective=objective, dual_bound=lower, dual_bound_raw=lower_raw,
                    primal_infeasibility=infeas)

    def gap_fields(self, chk, strongest):
        """The certified gap of check ``chk`` against the strongest bound so far (the tree's
        _retain_stronger_lower), with the tree's acceptance predicate _gap_accepts."""
        lower = max(chk["dual_bound"], strongest)
        upper = chk["objective"]
        available = math.isfinite(lower)
        certified = math.isfinite(upper)
        scale = max(abs(upper), abs(lower)) if (available and certified) else math.inf
        gap = ((upper - lower) / scale if scale > 0 else 0.0) if (available and certified) else math.inf
        accepted = _gap_accepts(available, certified, gap, chk["primal_infeasibility"], upper, self._tol)
        return dict(lower_bound=lower, certified_gap=gap, gap_accepted=bool(accepted))

    def _schedule(self, max_blocks):
        """Blocks at which a check is evaluated: every block on the residual arm, and on the gap arm with
        gap_schedule="every"; otherwise the tree's schedule (the leading zero-block check, then 1, 2, 4, ... blocks)."""
        if self.criterion == "relative_residuals" or self.gap_schedule == "every":
            return None
        points, total = set(), 0
        for seg in _check_schedule(max_blocks):
            total += seg
            points.add(total)
        return points

    def _done(self, chk, tol):
        """True when the solve stops at this check (before the iteration limit)."""
        if not chk["finite"] or math.isnan(chk["residual"]):
            return True
        if self.criterion == "relative_residuals":
            return chk["residual"] <= tol
        return chk["gap_accepted"]

    def _next_omega(self, omega, dx, dy, blocks):
        """The primal-weight rule after block ``blocks`` (0-based): omega <- sqrt(omega dy / dx),
        skipped when either motion is at most 1e-5 or nonfinite, and after ``omega_freeze`` blocks;
        ``omega_max_factor`` limits the change per block."""
        frz = self.omega_freeze
        if (dx > 1e-5 and dy > 1e-5 and math.isfinite(dx) and math.isfinite(dy)
                and not (frz is not None and blocks >= frz)):
            new = math.sqrt(omega * dy / dx)
            fac = self.omega_max_factor
            if fac is not None:
                new = min(max(new, omega / float(fac)), omega * float(fac))
            omega = new
            if self.dt == jnp.float32:
                omega = float(np.float32(omega))
        return omega

    def _evaluate(self, xh, yh, blocks, strongest):
        chk = self.residual(xh, yh)
        chk.update(self.gap_fields(chk, strongest))
        return chk, max(strongest, chk["dual_bound"])

    def _termination(self, chk, tol, blocks, max_blocks):
        met = (chk["residual"] <= tol if self.criterion == "relative_residuals"
               else chk["gap_accepted"])
        if chk["finite"] and not math.isnan(chk["residual"]) and met:
            return "solved"
        if not chk["finite"] or math.isnan(chk["residual"]):
            return "nonfinite"
        if blocks >= max_blocks:
            return "iteration_limit"
        return "nonfinite"

    # ---- the solve -------------------------------------------------------------------
    def solve(self, tol, max_blocks, dual_start=-1.0, log=None, time_limit=None):
        n, nb, mb, block = self.n, self.nb, self.mb, self.block
        t0 = time.perf_counter()
        xr = []
        for b in range(nb):
            if b < self.resident:
                xr.append(self._zeros_block())
            else:
                xr.append(np.zeros((mb, n), self.np_dt))
        off = np.ones((n, n), bool); np.fill_diagonal(off, False)
        yr = jnp.asarray(np.where(off, dual_start, 0.0).astype(self.np_dt))
        del off
        omega = 1.0
        xh = [np.zeros((mb, n), self.np_dt) if self.aux == "host" else self._zeros_block()
              for _ in range(nb)]
        yh = yr
        blocks = 0
        history = []
        self._tol = float(tol)
        due = self._schedule(max_blocks)
        strongest = -math.inf
        chk, strongest = self._evaluate(xh, yh, 0, strongest)
        chk.update(blocks=0, iters=0, seconds=time.perf_counter() - t0, omega=omega)
        history.append(chk)
        if log:
            log(chk)
        P = jnp.zeros((n, n), self.dt)
        stopped_by = None
        while blocks < max_blocks and not self._done(chk, tol):
            if time_limit is not None and time.perf_counter() - t0 > time_limit:
                stopped_by = "time_limit"
                break
            xs = [self._keep(xr[b], self.aux, copy=True) if b < self.resident else xr[b].copy()
                  for b in range(nb)]
            ys = np.asarray(yr)                       # host copy, for the weight (v2 memory)
            tw = jnp.asarray(self.tau / omega, self.dt)
            sw = jnp.asarray(self.sigma * omega, self.dt)
            for k in range(block):
                last = k == block - 1
                for b in range(nb):
                    host = b >= self.resident
                    cur = jax.device_put(xr[b]) if host else xr[b]
                    if last:
                        new, P, xhb = self._step_last(cur, yr, P, self.tl[b], self.hd[b], self.cp[b], tw)
                        xh[b] = self._keep(xhb, self.aux)
                        del xhb
                    else:
                        new, P = self._step(cur, yr, P, self.tl[b], self.hd[b], self.cp[b], tw)
                    if host:
                        xr[b] = np.asarray(new)
                        del new
                    else:
                        xr[b] = new
                if last:
                    yr, yh, P = self._dual_last(yr, P, self.W, sw)
                else:
                    yr, P = self._dual(yr, P, self.W, sw)
            ddx = 0.0
            for b in range(nb):
                ddx += float(self._dx2(self._get(xr, b), self._get(xs, b)))
            del xs
            dx = math.sqrt(ddx) / math.sqrt(self.tau)
            dy = math.sqrt(float(self._dy2(yr, jax.device_put(ys)))) / math.sqrt(self.sigma)
            del ys
            omega = self._next_omega(omega, dx, dy, blocks)
            blocks += 1
            if due is not None and blocks not in due and blocks < max_blocks:
                continue                                # the gap arm checks on the tree's schedule
            chk, strongest = self._evaluate(xh, yh, blocks, strongest)
            chk.update(blocks=blocks, iters=blocks * block, seconds=time.perf_counter() - t0,
                       omega=omega)
            history.append(chk)
            if log:
                log(chk)
        if stopped_by is None:
            stopped_by = self._termination(chk, tol, blocks, max_blocks)
        xh_host = [np.asarray(xh[b]) for b in range(nb)]
        return dict(xh=xh_host, yh=np.asarray(yh), blocks=blocks, iters=blocks * block,
                    seconds=time.perf_counter() - t0, termination=stopped_by, check=chk,
                    history=history, omega=omega)

    def flow(self, xh_blocks):
        """The m x n flow G from the returned arc blocks (padding removed)."""
        return np.concatenate(xh_blocks, axis=0)[:self.m]
