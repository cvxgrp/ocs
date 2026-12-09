"""The flow kernel variant: the primal pass of the OCS flow iteration as one fused Pallas (Triton)
kernel (0.3.9; ``ocs.variants.FlowKernel``, a GPU with Triton is required, ``interpret=True`` runs
the same kernel in Pallas's interpreter for tests).

One program per arc a, its row of the flow held in registers (BLOCK = the next power of two
>= n; lanes >= n are masked and never read or written):

    v       = x[a] - tw (Q[tail_a] - Q[head_a])               the rows of K^T y, gathered
    x_hat   = the projection of v onto {u >= 0, sum u <= c_a}  OCS's CappedSimplex.prox with
              its scalar step: Michelot's Newton iteration from mu = 0, the same formulas,
              the same 64-step limit and the same final shrink, run until this row stops moving
    P[tail_a] += 2 x_hat - x[a],  P[head_a] -= 2 x_hat - x[a]  atomic adds: K (2 x_hat - x)
    x[a]   <- x[a] + rho (x_hat - x[a])

so each iteration reads the flow once and writes it once, plus two dual rows and two atomic
row updates per arc.  The XLA path (mcf_stream) forms K^T y, the projection's masked passes,
the scatter-adds and the relaxation as separate full-size passes.  K is still applied only
through gathers and scatter-adds of rows (matvec/rmatvec); it is never formed.

Per-row termination of the Newton loop gives each row the multiplier the shared loop gives it:
in OCS's loop a row that has stopped moving keeps its multiplier while other rows continue.
Sums are reduced in a different order, so values agree with the XLA path to rounding.

``FusedFlow`` is flow_stream.StreamedFlow with this kernel as its primal pass (one arc block,
the flow resident on the GPU).  The dual step, the weight rule and the stopping test are
StreamedFlow's, which were checked against OCS.  Its defaults are the configuration the paper
reports: the plain PDHG step (rho = 1), the weight update frozen after 20 blocks, arcs stored
in tail order, single precision.

Ported from the release campaign's job copy (mcf_pallas.py, release_20261106, from e6d666b3)
with the kernel and the iteration unchanged; the weight freeze is a constructor argument
(``omega_freeze``) in place of an attribute the job script set.
"""
from __future__ import annotations

import functools
import gc

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from .flow_stream import StreamedFlow, to_q, from_q, power_norm_chunked
from .equilibrate import STEP_NORM_ITERS


class _RowView:
    """Row chunks of one device array, sliced when asked for (no reference cycle)."""
    __slots__ = ("X", "ranges")

    def __init__(self, X, ranges):
        self.X, self.ranges = X, ranges

    def __getitem__(self, b):
        a, e = self.ranges[b]
        return self.X[a:e]


def morton_order(points, bits=16):
    """Node indices sorted by the Morton (Z-order) code of their positions in the unit square."""
    q = np.clip((points * (1 << bits)).astype(np.int64), 0, (1 << bits) - 1)

    def spread(v):
        v = (v | (v << 16)) & 0x0000FFFF0000FFFF
        v = (v | (v << 8)) & 0x00FF00FF00FF00FF
        v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0F
        v = (v | (v << 2)) & 0x3333333333333333
        v = (v | (v << 1)) & 0x5555555555555555
        return v

    code = spread(q[:, 0]) | (spread(q[:, 1]) << 1)
    return np.argsort(code, kind="stable")


def _primal_kernel(tl_ref, hd_ref, cap_ref, tw_ref, xr_ref, q_ref, p_in_ref, *refs,
                   n, block, rho, margin, max_steps, emit_xh, warm_mu, variant):
    del p_in_ref                                    # aliased to the P output
    if warm_mu:
        mu_in_ref, refs = refs[0], refs[1:]
        del mu_in_ref                               # aliased to the mu output
    xr_out_ref, p_ref = refs[0], refs[1]
    a = pl.program_id(0)
    t = tl_ref[a]
    h = hd_ref[a]
    cap = cap_ref[a]
    tw = tw_ref[0]
    mask = jnp.arange(block) < n
    xr = plgpu.load(xr_ref.at[a, pl.ds(0, block)], mask=mask, other=0.0)
    qt = plgpu.load(q_ref.at[t, pl.ds(0, block)], mask=mask, other=0.0)
    qh = plgpu.load(q_ref.at[h, pl.ds(0, block)], mask=mask, other=0.0)
    v = xr - tw * (qt - qh)
    zero = jnp.zeros((), v.dtype)
    positive = jnp.maximum(v, zero)                 # masked lanes are 0
    need = jnp.sum(positive) > cap

    def body(state):
        mu, k, _moving = state
        active = (v - mu * tw > zero) & mask
        mass = jnp.sum(jnp.where(active, v, zero))
        slope = tw * jnp.sum(active.astype(v.dtype))
        root = jnp.where(slope > zero, (mass - cap) / jnp.where(slope > zero, slope, 1.0), mu)
        moved = need & (root > mu)
        return jnp.where(moved, root, mu), k + 1, moved.astype(jnp.int32)

    def cond(state):
        return (state[2] > 0) & (state[1] < max_steps)

    start = zero
    if warm_mu:
        # Warm start: the row's multiplier from the previous iteration, kept only when it lies
        # at or below this iteration's root, i.e. phi(mu0) = sum max(0, v - mu0 tw) - cap >= 0.
        # Newton's iteration from any point at or below the root rises monotonically to the
        # same root (phi is convex, decreasing and piecewise linear), so the multiplier and the
        # projection are those of the start from zero; only the number of steps changes.
        mu0 = refs[-1][a]
        excess = jnp.sum(jnp.maximum(v - mu0 * tw, zero)) - cap
        start = jnp.where(need & (mu0 > zero) & (excess >= zero), mu0, zero)
    if variant == "no_newton":                      # timing diagnostic only
        mu = start
    else:
        mu, _k, _m = lax.while_loop(cond, body, (start, jnp.int32(0), need.astype(jnp.int32)))
    projected = jnp.where(need, jnp.maximum(v - mu * tw, zero), positive)
    total = jnp.sum(projected)
    over = total > cap
    shrink = jnp.where(over, cap / jnp.where(over, total, 1.0) * margin, 1.0)
    xh = projected * shrink
    d = 2.0 * xh - xr
    if variant != "no_atomics":                     # timing diagnostic only
        plgpu.atomic_add(p_ref, (t, pl.ds(0, block)), d, mask=mask)
        plgpu.atomic_add(p_ref, (h, pl.ds(0, block)), -d, mask=mask)
    plgpu.store(xr_out_ref.at[a, pl.ds(0, block)], xr + rho * (xh - xr), mask=mask)
    if emit_xh:
        plgpu.store(refs[2].at[a, pl.ds(0, block)], xh, mask=mask)
    if warm_mu:
        refs[-1][a] = jnp.where(need, mu, zero)


def make_primal_pass(m, n, dtype, *, rho=1.9, emit_xh=False, num_warps=None, interpret=False,
                     warm_mu=False, variant="full"):
    """f(xr, Q, P, tail, head, caps, tw) -> (xr_new, P_new[, x_hat]); xr and P are updated in place.
    With warm_mu: f(xr, Q, P, mu, tail, head, caps, tw) -> (xr_new, P_new[, x_hat], mu_new)."""
    if not interpret:
        # JAX 0.11.1's Pallas/Triton table omits the RTX 5090 (SM 12.0) and refuses to lower the
        # kernel there; register it as the transport kernels do (no-op on every other device).
        from ..transport._pallas_compat import ensure_pallas_device
        ensure_pallas_device(jax.devices()[0])
    block = int(pl.next_power_of_2(n))
    eps = float(np.finfo(np.dtype(dtype)).eps)
    margin = 1.0 - 2.0 * eps * (np.ceil(np.log2(n + 1)) + 2.0)    # CappedSimplex.prox's shrink margin
    if num_warps is None:
        num_warps = 4 if block <= 1024 else 8 if block <= 4096 else 16 if block <= 8192 else 32
    kernel = functools.partial(_primal_kernel, n=n, block=block, rho=rho, margin=margin,
                               max_steps=CapLimit.steps, emit_xh=emit_xh, warm_mu=warm_mu,
                               variant=variant)
    out_shape = [jax.ShapeDtypeStruct((m, n), dtype), jax.ShapeDtypeStruct((n, n), dtype)]
    if emit_xh:
        out_shape.append(jax.ShapeDtypeStruct((m, n), dtype))
    aliases = {4: 0, 6: 1}
    if warm_mu:
        out_shape.append(jax.ShapeDtypeStruct((m,), dtype))
        aliases[7] = len(out_shape) - 1
    call = pl.pallas_call(kernel, out_shape=tuple(out_shape), grid=(m,),
                          input_output_aliases=aliases, interpret=interpret,
                          compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=1),
                          name="ocs_flow_primal_pass")

    if warm_mu:
        def f(xr, Q, P, mu, tl, hd, caps, tw):
            return call(tl, hd, caps, jnp.reshape(tw, (1,)).astype(dtype), xr, Q, P, mu)
        return jax.jit(f, donate_argnums=(0, 2, 3))

    def f(xr, Q, P, tl, hd, caps, tw):
        return call(tl, hd, caps, jnp.reshape(tw, (1,)).astype(dtype), xr, Q, P)

    return jax.jit(f, donate_argnums=(0, 2))


class CapLimit:
    #: CappedSimplex._max_steps (OCS): the Newton loop's step limit
    from ..prox.library import CappedSimplex as _CS
    steps = int(_CS._max_steps)


class FusedFlow(StreamedFlow):
    """StreamedFlow with the fused kernel as its primal pass (the flow resident, one arc block)."""

    def __init__(self, n, tail, head, caps, w_offdiag, *, dtype="float32", num_warps=None,
                 interpret=False, arc_order="tail", node_order=None, warm_mu=False,
                 host_loop=None, omega_freeze=20, aux="device", **kw):
        kw.pop("block_bytes", None)
        kw.pop("resident_blocks", None)
        variant = "full"                                # the timing diagnostics are not shipped
        kw["omega_freeze"], kw["aux"] = omega_freeze, aux
        # arc_order="tail" stores the arcs sorted by (tail, head): a relabeling of the rows of
        # the flow, undone by ``flow``.  Consecutive programs then share their tail row of the
        # dual (gather) and of K x (atomic adds), so those accesses hit the L2 cache.
        tail, head, caps = np.asarray(tail), np.asarray(head), np.asarray(caps)
        # The norms come from the caller's own labels, before the relabelings below, so the
        # power start (and with it the steps and the residual scale) is the one StreamedFlow
        # uses on the same input.
        if kw.get("nu") is None:
            kw["nu"] = power_norm_chunked(n, tail, head)
        if kw.get("step_norm") is None:
            kw["step_norm"] = power_norm_chunked(n, tail, head, iters=STEP_NORM_ITERS)
        # node_order: positions of the nodes (n x 2).  Nodes are then numbered along a Morton
        # (Z-order) curve: another relabeling, undone by ``flow`` and ``unmap_dual``.  An arc's
        # head is a spatial neighbor of its tail in these networks, so with tail-sorted arcs the
        # head rows a program touches were touched shortly before, and stay in the L2 cache.
        self.order = self.rank = None
        if node_order is not None:
            self.order = morton_order(np.asarray(node_order))
            self.rank = np.empty(n, np.int64)
            self.rank[self.order] = np.arange(n)
            tail, head = self.rank[tail], self.rank[head]
            Wq = to_q(np.asarray(w_offdiag, np.float32), n)
            w_offdiag = from_q(Wq[np.ix_(self.order, self.order)])
            del Wq
        self.perm = None
        if arc_order == "tail":
            self.perm = np.lexsort((head, tail))
            tail, head, caps = tail[self.perm], head[self.perm], caps[self.perm]
        elif arc_order != "given":
            raise ValueError("arc_order must be 'given' or 'tail'")
        self.arc_order = arc_order
        super().__init__(n, tail, head, caps, w_offdiag, dtype=dtype, block_bytes=1 << 62,
                         resident_blocks=None, **kw)
        assert self.nb == 1 and self.mb == self.m
        dt = np.float64 if dtype == "float64" else np.float32
        self.warm_mu = bool(warm_mu)
        common = dict(rho=self.rho, num_warps=num_warps, interpret=interpret, warm_mu=self.warm_mu,
                      variant=variant)
        self._step = make_primal_pass(self.m, self.n, dt, emit_xh=False, **common)
        self._step_last = make_primal_pass(self.m, self.n, dt, emit_xh=True, **common)
        step, step_last = self._step, self._step_last
        dual, dual_last = self._dual, self._dual_last
        tl, hd, cp, W, block = self.tl[0], self.hd[0], self.cp[0], self.W, self.block
        warm = self.warm_mu

        def run_block(xr, yr, P, mu, tw, sw):
            # The block's 100 iterations as one device loop (no host dispatch per iteration):
            # 99 iterations, then the last, which also returns (x_hat, y_hat).  mu carries the
            # rows' projection multipliers between iterations (warm_mu), else it is unused.
            def primal(xr, yr, P, mu, last):
                f = step_last if last else step
                if warm:
                    out = f(xr, yr, P, mu, tl, hd, cp, tw)
                    return out[:-1], out[-1]
                return f(xr, yr, P, tl, hd, cp, tw), mu

            def body(_k, st):
                xr, yr, P, mu = st
                (xr, P), mu = primal(xr, yr, P, mu, False)
                yr, P = dual(yr, P, W, sw)
                return xr, yr, P, mu
            xr, yr, P, mu = lax.fori_loop(0, block - 1, body, (xr, yr, P, mu))
            (xr, P, xh), mu = primal(xr, yr, P, mu, True)
            yr, yh, P = dual_last(yr, P, W, sw)
            return xr, yr, P, mu, xh, yh

        self._run_block = jax.jit(run_block, donate_argnums=(0, 1, 2, 3))
        self._kidx = (tl, hd, cp)
        # Flows above 8 GB step from the host (``host_loop``): inside the device loop XLA can
        # keep a second copy of the loop-carried flow, which does not fit at those sizes.
        self.host_loop = (self.m * self.n * np.dtype(dt).itemsize > (8 << 30)
                          if host_loop is None else bool(host_loop))

        # The stopping check (StreamedFlow.residual, XLA) runs over row chunks of about 1 GB, so
        # its temporaries are chunk-sized while the kernel keeps the flow as one array.
        rows = max(1, (1 << 30) // (self.n * np.dtype(dt).itemsize))
        self._ranges = [(a, min(a + rows, self.m)) for a in range(0, self.m, rows)]

        def dx2_rows(xr, xs_chunk, start):
            # ||x[start:start+k] - xs_chunk||^2 with the slice inside the jit, so XLA fuses it
            # into the reduction and never forms a flow-sized temporary.
            seg = lax.dynamic_slice_in_dim(xr, start, xs_chunk.shape[0], axis=0)
            d = seg - xs_chunk
            return jnp.sum(d * d)

        self._dx2_rows = jax.jit(dx2_rows)
        tl_np, hd_np, cp_np = np.asarray(self.tl[0]), np.asarray(self.hd[0]), np.asarray(self.cp[0])
        self._chunk_idx = ([jnp.asarray(tl_np[a:b]) for a, b in self._ranges],
                           [jnp.asarray(hd_np[a:b]) for a, b in self._ranges],
                           [jnp.asarray(cp_np[a:b]) for a, b in self._ranges])

    def initial_mu(self):
        return jnp.zeros((self.m if self.warm_mu else 1,), self.dt)

    def residual(self, xh, yh):
        """StreamedFlow.residual over row chunks of the single flow array (same quantities)."""
        view = _RowView(xh[0], self._ranges)
        saved = (self.tl, self.hd, self.cp, self.nb)
        self.tl, self.hd, self.cp = self._chunk_idx
        self.nb = len(self._ranges)
        try:
            return super().residual(view, yh)
        finally:
            self.tl, self.hd, self.cp, self.nb = saved
            # A class defined inside this method (the first version) formed a reference cycle
            # with the flow, which then stayed on the device until Python's cyclic collector
            # ran: one flow-sized array per check.  The view is a module-level class, with no
            # cycle, so the flow is released here (checked with mem_probe_fused.py).
            view.X = None

    def flow(self, xh_blocks):
        """The m x n flow G in the instance's arc order."""
        G = np.concatenate(xh_blocks, axis=0)[:self.m]
        if self.perm is not None:
            out = np.empty_like(G)
            out[self.perm] = G
            G = out
        if self.rank is not None:
            G = G[:, self.rank]                       # destination columns back to the instance's labels
        return G

    def unmap_dual(self, yh):
        """The Q-form dual in the instance's node labels."""
        if self.rank is None:
            return yh
        yh = np.asarray(yh)
        return yh[np.ix_(self.rank, self.rank)]

    def solve(self, tol, max_blocks, dual_start=-1.0, log=None, time_limit=None):
        """StreamedFlow.solve with each 100-iteration block run by ``_run_block``: the same
        iteration, weight rule and check, without a host dispatch per iteration."""
        import math, time
        n, block = self.n, self.block
        t0 = time.perf_counter()
        xr = jnp.zeros((self.mb, n), self.dt)
        off = np.ones((n, n), bool); np.fill_diagonal(off, False)
        yr = jnp.asarray(np.where(off, dual_start, 0.0).astype(self.np_dt))
        del off
        omega = 1.0
        xh, yh = [jnp.zeros((self.mb, n), self.dt)], yr
        blocks, history = 0, []
        # release_20261106: the release's criteria and check schedule (mcf_stream.StreamedFlow).
        self._tol = float(tol)
        due = self._schedule(max_blocks)
        strongest = -math.inf
        chk, strongest = self._evaluate(xh, yh, 0, strongest)
        chk.update(blocks=0, iters=0, seconds=time.perf_counter() - t0, omega=omega)
        history.append(chk)
        if log:
            log(chk)
        P = jnp.zeros((n, n), self.dt)
        mu = self.initial_mu()
        stopped_by = None
        while blocks < max_blocks and not self._done(chk, tol):
            if time_limit is not None and time.perf_counter() - t0 > time_limit:
                stopped_by = "time_limit"
                break
            xs = jnp.array(xr, copy=True) if self.aux == "device" else np.asarray(xr)
            ys = np.asarray(yr)
            tw = jnp.asarray(self.tau / omega, self.dt)
            sw = jnp.asarray(self.sigma * omega, self.dt)
            xh = None                                  # the last check is done with it
            if self.host_loop:
                # One kernel call per iteration from the host, each updating the flow in place
                # at the top level (large flows; same arithmetic as _run_block).
                xhb = None
                for k in range(block):
                    last = k == block - 1
                    f = self._step_last if last else self._step
                    out = f(xr, yr, P, mu, *self._kidx, tw) if self.warm_mu else f(xr, yr, P, *self._kidx, tw)
                    if self.warm_mu:
                        out, mu = out[:-1], out[-1]
                    if last:
                        xr, P, xhb = out
                        yr, yh, P = self._dual_last(yr, P, self.W, sw)
                    else:
                        xr, P = out
                        yr, P = self._dual(yr, P, self.W, sw)
            else:
                xr, yr, P, mu, xhb, yh = self._run_block(xr, yr, P, mu, tw, sw)
            xh = [xhb]
            del xhb
            if self.aux == "device":
                ddx = float(self._dx2(xr, xs))
            else:                                      # the host copy returns in ~1 GB row chunks
                ddx = 0.0
                for a, e in self._ranges:
                    ddx += float(self._dx2_rows(xr, jax.device_put(xs[a:e]), a))
            dx = math.sqrt(ddx) / math.sqrt(self.tau)
            dy = math.sqrt(float(self._dy2(yr, jax.device_put(ys)))) / math.sqrt(self.sigma)
            del xs, ys
            # The weight rule (StreamedFlow._next_omega): omega_freeze stops the update after that
            # many blocks, omega_max_factor limits its change per block (None: the rule unchanged).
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
        return dict(xh=[np.asarray(xh[0])], yh=np.asarray(yh), blocks=blocks, iters=blocks * block,
                    seconds=time.perf_counter() - t0, termination=stopped_by, check=chk,
                    history=history, omega=omega)
