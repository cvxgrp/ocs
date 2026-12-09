"""Streamed OCS-OT: the frozen ocs.transport (0.3.4) recurrence with the plan and
the cost in pinned host memory, in row blocks.  Experimental; not in any release.

The installed package is imported read-only.  The recurrence is the installed
accelerated ``cached_step`` with execution 'pallas':

    un = u + sigma*(rb - p);  vn = v + sigma*(cb - q)                 (pre, O(N))
    one pass over row blocks: H2D X_b (zero on the first update) and C_b (or
        generate C_b on the device from the problem's points), the installed
        Pallas tile kernel on the block (same 32 x 128 tiles, same in-tile sums;
        derived from the installed source by dropping only its two final
        reductions), D2H of the new X_b into the pinned plan
    rn, cn = the installed reductions of the full tile-partial arrays (same XLA
        op on the same shapes); theta, extrapolation, tau, sigma          (post)

There is no restart or Halpern step in the transport path, so there is none here.

Acceptance (``accuracy``), as in PreparedQuadraticOT:
* ``None`` / ``"relative_residuals"`` (the default, read from
  ``_prepared.DEFAULT_ACCURACY`` at construction): every 100 updates and at the
  cap, e_p and e_d of criterion e-stop-res at 1e-3 are evaluated in float64 by
  ``_residuals.BlockedResiduals`` in TWO tiled passes over the same row blocks
  as the iteration (plan rows H2D from the pinned plan, cost rows H2D or
  generated on the device).  No dense plan or cost is formed on the device and
  the f32 screen is not evaluated.
* ``"marginal_bracket"``: every 100 updates the f32 screen is evaluated, fused
  into the 100th update's pass; the float64 gate (the installed _assessment.py
  formulas, criterion (7) at 1e-3) runs as four tiled passes when the screen
  passes or at the cap, exactly as scheduled by PreparedQuadraticOT.solve.
The returned plan is the pinned iteration buffer itself.

Ported into the package tree from ot_stream_20261023/src/ot_stream.py (v4,
sha256 46b30797...): the RTX 5090 Pallas shim import is replaced by the
package's ``_pallas_compat.ensure_pallas_device``, CuPy is imported at
construction, and the acceptance option above is added.  The recurrence and
the marginal_bracket arithmetic are unchanged.
"""
from collections import deque
from dataclasses import dataclass
import hashlib
import inspect
import os
import time
from types import MappingProxyType
from typing import Mapping

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from . import _first_order as _fo
from . import _prepared as _pr
from ._residuals import BlockedResiduals, TOLERANCE, check_accuracy, passed as _criterion_passed

cp = None  # CuPy, imported by the constructor (the module itself imports on a CPU)


def _import_cupy():
    global cp
    if cp is None:
        import cupy
        cp = cupy
    return cp

BR, BC = 32, 128
f32, f64 = jnp.float32, jnp.float64


# ---------------------------------------------------------------- installed code
def _derive_raw_update():
    src = inspect.getsource(_fo.tiled_update)
    tail = ("    r=jnp.sum(rp,axis=1).reshape(-1)[:m]\n"
            "    c=jnp.sum(cp,axis=0).reshape(-1)[:n]\n"
            "    return xn,r,c\n")
    if not src.endswith(tail):
        raise RuntimeError("installed tiled_update differs from the expected 0.3.4 source")
    raw = src[:-len(tail)] + "    return xn,rp,cp\n"
    raw = raw.replace("def tiled_update(", "def tiled_update_raw(", 1)
    ns = dict(_fo.__dict__)
    exec(compile(raw, "<tiled_update_raw: installed tiled_update without its final reductions>", "exec"), ns)
    return ns["tiled_update_raw"], src, raw


tiled_update_raw, _INSTALLED_KERNEL_SRC, _DERIVED_KERNEL_SRC = _derive_raw_update()
_STEP_SRC = inspect.getsource(_fo.cached_step)
_INIT_SRC = inspect.getsource(_fo.centered_initial_state)
_SCREEN_SRC = inspect.getsource(_fo.screening)
for _needle, _src in (("un=u+sigma*(rb-p);vn=v+sigma*(cb-q)", _STEP_SRC),
                      ("theta=lax.rsqrt(1+2*mu*tau) if accelerated else jnp.float32(1)", _STEP_SRC),
                      ("return xn,un,vn,rn,cn,rn+theta*(rn-r),cn+theta*(cn-c),tau*theta,sigma/theta,k+1", _STEP_SRC),
                      ("row=jnp.sum(cost,axis=1);col=jnp.sum(cost,axis=0)", _INIT_SRC),
                      ("u,v,_=gram_start(row,col,p,q,mu,gram_rows(m,n))", _INIT_SRC),
                      ("return (state[0],u,v,*state[3:])", _INIT_SRC),
                      ("marginal=jnp.sqrt((jnp.sum(r*r)+jnp.sum(c*c))/(jnp.sum(p*p)+jnp.sum(q*q)))", _SCREEN_SRC),
                      ("dual=-jnp.dot(p,u)-jnp.dot(q,v)-jnp.sum(vpos*vpos)/(2*mu)", _SCREEN_SRC)):
    if _needle not in _src:
        raise RuntimeError("installed transport source differs from the expected 0.3.4 text: " + _needle)


def source_identity():
    h = lambda s: hashlib.sha256(s.encode()).hexdigest()
    return dict(installed_tiled_update_sha256=h(_INSTALLED_KERNEL_SRC),
                derived_raw_kernel_sha256=h(_DERIVED_KERNEL_SRC),
                installed_cached_step_sha256=h(_STEP_SRC),
                installed_centered_initial_state_sha256=h(_INIT_SRC),
                installed_screening_sha256=h(_SCREEN_SRC),
                first_order_file=_fo.__file__, prepared_file=_pr.__file__)


# ---------------------------------------------------------------- device functions
def _pre(u, v, rb, cb, p, q, sigma):
    un = u+sigma*(rb-p); vn = v+sigma*(cb-q)
    return un, vn


def _post(rp, cp_, r, c, tau, sigma, mu, k):
    m = r.shape[0]; n = c.shape[0]
    rn = jnp.sum(rp, axis=1).reshape(-1)[:m]
    cn = jnp.sum(cp_, axis=0).reshape(-1)[:n]
    theta = lax.rsqrt(1+2*mu*tau)
    return rn, cn, rn+theta*(rn-r), cn+theta*(cn-c), tau*theta, sigma/theta, k+1


def _block_core(xb, cb, u, v, tau, mu, rp, cp_, i0, t0):
    mb = xb.shape[0]
    ub = lax.dynamic_slice(u, (i0,), (mb,))
    xn, rpb, cpb = tiled_update_raw(xb, cb, ub, v, tau, mu)
    rp = lax.dynamic_update_slice(rp, rpb, (t0, 0, 0))
    cp_ = lax.dynamic_update_slice(cp_, cpb, (t0, 0, 0))
    return xn, rp, cp_, ub


def _block(xb, cb, u, v, tau, mu, rp, cp_, i0, t0):
    return _block_core(xb, cb, u, v, tau, mu, rp, cp_, i0, t0)[:3]


def _block_screen(xb, cb, u, v, tau, mu, rp, cp_, i0, t0, srow, scol, sscal, bidx):
    xn, rp, cp_, ub = _block_core(xb, cb, u, v, tau, mu, rp, cp_, i0, t0)
    srow = lax.dynamic_update_slice(srow, jnp.sum(xn, axis=1), (i0,))
    scol = lax.dynamic_update_slice(scol, jnp.sum(xn, axis=0)[None, :], (bidx, 0))
    vpos = jnp.maximum(-ub[:, None]-v[None, :]-cb, 0)
    s = jnp.stack([jnp.sum(cb*xn), jnp.sum(xn*xn), jnp.sum(vpos*vpos)])
    sscal = lax.dynamic_update_slice(sscal, s[None, :], (bidx, 0))
    return xn, rp, cp_, srow, scol, sscal


def _screen_final(srow, scol, sscal, p, q, u, v, mu):
    r = srow-p; c = jnp.sum(scol, axis=0)-q
    marginal = jnp.sqrt((jnp.sum(r*r)+jnp.sum(c*c))/(jnp.sum(p*p)+jnp.sum(q*q)))
    primal = jnp.sum(sscal[:, 0])+mu/2*jnp.sum(sscal[:, 1])
    dual = -jnp.dot(p, u)-jnp.dot(q, v)-jnp.sum(sscal[:, 2])/(2*mu)
    rawgap = (primal-dual)/jnp.maximum(jnp.abs(primal), jnp.abs(dual))
    return jnp.stack([marginal, rawgap, primal, dual])


def _init_block(cb, rowv, colp, i0, bidx):
    rowv = lax.dynamic_update_slice(rowv, jnp.sum(cb, axis=1), (i0,))
    colp = lax.dynamic_update_slice(colp, jnp.sum(cb, axis=0)[None, :], (bidx, 0))
    ok = jnp.all(jnp.isfinite(cb)) & (jnp.min(cb) >= 0)
    return rowv, colp, ok


def _init_final(rowv, colp, p, q, mu, step_norm):
    m = rowv.shape[0]; n = colp.shape[1]
    row = rowv; col = jnp.sum(colp, axis=0)   # K c, accumulated block by block in _start
    # K K^T y = -(K c + mu b) by conjugate gradients through the operator's products only
    u, v, _ = _fo.gram_start(row, col, p, q, mu, _fo.gram_rows(m, n))
    # tau sigma ||K||^2 = 0.99, ||K|| the products-based estimate (_norm.step_norm)
    tau = jnp.float32(1)/jnp.float32(mu); sigma = jnp.float32(.99)*jnp.float32(mu)/jnp.square(jnp.float32(step_norm))
    return (u, v, jnp.zeros(m, f32), jnp.zeros(n, f32), jnp.zeros(m, f32), jnp.zeros(n, f32),
            tau, sigma, jnp.int32(0))


def _validate_pq(p, q):  # traced under x64, as the installed validate
    return (jnp.all(jnp.isfinite(p)) & jnp.all(jnp.isfinite(q)) & (jnp.min(p) >= 0) & (jnp.min(q) >= 0) &
            (jnp.sum(p.astype(f64)) > 0) & (jnp.sum(p.astype(f64)) == jnp.sum(q.astype(f64))))


# tiled float64 gate: the formulas of the installed ocs/transport/_assessment.py
def _gA(xb, cb, u, v, i0, R, CC, PR, acc):
    x = xb.astype(f64); c = cb.astype(f64); mb = x.shape[0]
    ub = lax.dynamic_slice(u, (i0,), (mb,))
    fin = (jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(c))).astype(f64)
    R = lax.dynamic_update_slice(R, jnp.sum(x, axis=1), (i0,))
    CC = CC+jnp.sum(x, axis=0)
    PR = lax.dynamic_update_slice(PR, jnp.sum(jnp.maximum(x, 0), axis=1), (i0,))
    acc = acc+jnp.stack([jnp.sum(x*x), jnp.sum(jnp.minimum(x, 0)**2), jnp.sum(c*x),
                         jnp.sum(jnp.maximum(ub[:, None]+v[None, :]-c, 0)**2), 1-fin, 0.])
    acc = acc.at[5].set(jnp.minimum(jnp.where(jnp.isnan(acc[5]), jnp.inf, acc[5]), jnp.min(x)))
    return R, CC, PR, acc


def _gB(xb, rs, i0, SCOL):
    x = xb.astype(f64); mb = x.shape[0]
    rsb = lax.dynamic_slice(rs, (i0,), (mb,))
    return SCOL+jnp.sum(jnp.maximum(x, 0)*rsb[:, None], axis=0)


def _gC(xb, rs, cs, i0, ZR, ZC):
    x = xb.astype(f64); mb = x.shape[0]
    rsb = lax.dynamic_slice(rs, (i0,), (mb,))
    z = jnp.maximum(x, 0)*rsb[:, None]*cs[None, :]
    return lax.dynamic_update_slice(ZR, jnp.sum(z, axis=1), (i0,)), ZC+jnp.sum(z, axis=0)


def _gD(xb, cb, rs, cs, dp, dq, mass, add, i0, RR, RC, acc):
    x = xb.astype(f64); c = cb.astype(f64); mb = x.shape[0]
    rsb = lax.dynamic_slice(rs, (i0,), (mb,)); dpb = lax.dynamic_slice(dp, (i0,), (mb,))
    z = jnp.maximum(x, 0)*rsb[:, None]*cs[None, :]
    z = z+jnp.where(add, dpb[:, None]*dq[None, :]/jnp.where(mass > 0, mass, 1), 0)
    RR = lax.dynamic_update_slice(RR, jnp.sum(z, axis=1), (i0,))
    RC = RC+jnp.sum(z, axis=0)
    acc = acc+jnp.stack([jnp.sum(c*z), jnp.sum(z*z), jnp.sum((z-x)**2)])
    return RR, RC, acc


def _row_scale(p, PR):
    return jnp.minimum(1, jnp.where(PR > 0, p/jnp.where(PR > 0, PR, 1), 1))


def _col_scale(q, SCOL):
    return jnp.minimum(1, jnp.where(SCOL > 0, q/jnp.where(SCOL > 0, SCOL, 1), 1))


def _deficits(p, q, ZR, ZC):
    dp = p-ZR; dq = q-ZC
    eps = jnp.finfo(f64).eps
    valid = (jnp.min(dp) >= -64*eps*jnp.maximum(jnp.max(p), jnp.max(q))) & (jnp.min(dq) >= -64*eps*jnp.maximum(jnp.max(p), jnp.max(q)))
    dp = jnp.maximum(dp, 0); dq = jnp.maximum(dq, 0); mass = jnp.sum(dp)
    return dp, dq, mass, (mass > 0) & (jnp.sum(dq) > 0), valid


def _gfinal(p, q, u, v, reg, R, CC, accA, RR, RC, accD, valid):
    eps = jnp.finfo(f64).eps
    x2, neg2, cx, pen, nonfinite, xmin = (accA[i] for i in range(6))
    finite = (nonfinite == 0) & jnp.all(jnp.isfinite(p)) & jnp.all(jnp.isfinite(q)) & jnp.all(jnp.isfinite(u)) & \
        jnp.all(jnp.isfinite(v)) & jnp.isfinite(reg)
    admitted = finite & (reg > 0) & (jnp.min(p) >= 0) & (jnp.min(q) >= 0) & (jnp.sum(p) == jnp.sum(q))
    target = jnp.sqrt(jnp.sum(p*p)+jnp.sum(q*q))
    marginal = jnp.sqrt(jnp.sum((R-p)**2)+jnp.sum((CC-q)**2))/target
    rounded = jnp.sqrt(jnp.sum((RR-p)**2)+jnp.sum((RC-q)**2))/target
    negative = jnp.where(x2 > 0, jnp.sqrt(neg2/jnp.where(x2 > 0, x2, 1)), 0)
    raw = cx+reg/2*x2
    upper = accD[0]+reg/2*accD[1]
    lower = jnp.dot(p, u)+jnp.dot(q, v)-pen/(2*reg)
    width = upper-lower; scale = jnp.maximum(jnp.abs(upper), jnp.abs(lower))
    relative = jnp.where(scale > 0, width/jnp.where(scale > 0, scale, 1), jnp.where(width == 0, 0, jnp.inf))
    arithmetic_valid = admitted & valid & (target > 0) & (rounded <= 1e-12) & (width >= -128*eps*scale)
    passed = arithmetic_valid & (marginal <= 1e-3) & (negative <= 1e-3) & (relative >= 0) & (relative <= 1e-3)
    return dict(gate_pass=passed, arithmetic_valid=arithmetic_valid, marginal_relative=marginal,
                nonneg_violation_relative=negative, minimum=xmin, raw_objective=raw, upper=upper, lower=lower,
                width=width, relative_width=relative, rounded_marginal_relative=rounded,
                rounding_displacement=jnp.sqrt(accD[2]))


# ---------------------------------------------------------------- on-device cost generation
_GEN_SRC = r'''
extern "C" __global__ void gen_cost(const float* xs, const float* xt, const float* a2, const float* b2,
                                    float* out, const int rows, const int n, const int row0,
                                    const float cmax, const int variant, const int normalize) {
  long long idx = (long long)blockIdx.x*blockDim.x + threadIdx.x;
  long long total = (long long)rows*n;
  if (idx >= total) return;
  int i = (int)(idx / n), j = (int)(idx % n); int gi = row0 + i;
  float x0 = xs[2*gi], x1 = xs[2*gi+1], y0 = xt[2*j], y1 = xt[2*j+1];
  float d;
  if (variant == 0) d = __fmaf_rn(x1, y1, __fmul_rn(x0, y0));
  else if (variant == 1) d = __fadd_rn(__fmul_rn(x0, y0), __fmul_rn(x1, y1));
  else d = __fmaf_rn(x0, y0, __fmul_rn(x1, y1));
  float c = __fadd_rn(__fadd_rn(__fmul_rn(-2.0f, d), a2[gi]), b2[j]);
  c = (c > 0.0f) ? c : 0.0f;
  if (normalize) c = __fdiv_rn(c, cmax);
  out[idx] = c;
}
'''
_gen_kernel = None


def gen_kernel():
    global _gen_kernel
    if _gen_kernel is None:
        _gen_kernel = cp.RawKernel(_GEN_SRC, "gen_cost", options=("--fmad=false",))
    return _gen_kernel


GEN_VARIANT = int(os.environ.get("OT_STREAM_GEN_VARIANT", "0"))


def generate_block(out, xs_d, xt_d, a2_d, b2_d, rows, n, row0, cmax, normalize, variant=None):
    total = rows*n; threads = 256
    gen_kernel()(((total+threads-1)//threads,), (threads,),
                 (xs_d, xt_d, a2_d, b2_d, out, np.int32(rows), np.int32(n), np.int32(row0),
                  np.float32(cmax), np.int32(GEN_VARIANT if variant is None else variant), np.int32(normalize)))


def host_squared_norms(xs, xt):
    """a2, b2 exactly as POT 0.9.7 euclidean_distances forms them (numpy backend)."""
    return np.einsum("ij,ij->i", xs, xs), np.einsum("ij,ij->i", xt, xt)


# ---------------------------------------------------------------- results
def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


@dataclass(frozen=True)
class StreamedOTResult:
    plan: np.ndarray
    row_potential: np.ndarray
    column_potential: np.ndarray
    report: Mapping
    statistics: Mapping

    @property
    def accuracy_criterion(self):
        return self.report.get("accuracy_criterion", "marginal_bracket")

    @property
    def solved(self):
        return _criterion_passed(self.report)


class StreamedOTConvergenceError(RuntimeError):
    def __init__(self, iterations, report, statistics=None):
        self.iterations = iterations; self.report = _freeze(report); self.statistics = statistics
        super().__init__(f"Streamed quadratic OT did not meet its accuracy contract in {iterations} updates")


def _pinned(shape):
    # Exact-size page-locked buffer.  cp.cuda.alloc_pinned_memory goes through CuPy's pinned
    # memory pool, which rounds each request up to a power of two (19.6 GB -> 34.4 GB at N = 70,000).
    count = int(np.prod(shape))
    mem = cp.cuda.PinnedMemory(count*4)
    return np.frombuffer(cp.cuda.PinnedMemoryPointer(mem, 0), dtype=np.float32, count=count).reshape(shape)


# ---------------------------------------------------------------- solver
class StreamedQuadraticOT:
    """Square dense quadratic OT with the installed transport recurrence, streamed.

    cost_source='host': the cost is staged into pinned host memory and streamed
    H2D every update.  cost_source='points': the cost is regenerated on the device
    from the problem's own points (the public Gaussian generator's squared
    distances divided by their maximum) and never stored.
    """

    def __init__(self, n, *, regularization, cost_source="host", block_rows=None, block_bytes=64 << 20,
                 return_capacity=1, max_iterations=20000, accuracy=None):
        self.accuracy = check_accuracy(accuracy, _pr.DEFAULT_ACCURACY)
        if type(n) is not int or n < 2:
            raise ValueError("n must be an integer >= 2")
        if cost_source not in ("host", "points"):
            raise ValueError("cost_source must be 'host' or 'points'")
        reg = float(regularization)
        if not np.isfinite(reg) or reg <= 0:
            raise ValueError("regularization must be finite and positive")
        if jax.devices()[0].platform != "gpu":
            raise RuntimeError("requires an NVIDIA GPU")
        _import_cupy()
        from ._pallas_compat import ensure_pallas_device
        ensure_pallas_device(jax.devices()[0])
        t0 = time.perf_counter()
        self.n, self.cost_source, self.max_iterations = n, cost_source, max_iterations
        self.regularization = np.float32(reg)
        from ._norm import step_norm
        self._step_norm = step_norm(n, n)            # ||K|| from products, before any trace
        if block_rows:
            rows = block_rows
        else:  # balanced blocks of about block_bytes per array, rows a multiple of the 32-row tile
            nb = max(1, -(-4*n*n//block_bytes))
            rows = max(BR, -(-(-(-n//nb))//BR)*BR)
        rows = min(rows, -(-n//BR)*BR)
        if rows % BR:
            raise ValueError("block_rows must be a multiple of 32")
        self.block_rows = rows
        self.blocks = [(i0, min(n, i0+rows)) for i0 in range(0, n, rows)]
        self.nblocks = len(self.blocks)
        nr, nc = -(-n//BR), -(-n//BC)
        self._rp_shape, self._cp_shape = (nr, nc, BR), (nr, nc, BC)
        self.return_capacity, self._used = return_capacity, 0
        t = time.perf_counter()
        self._hc = _pinned((n, n)) if cost_source == "host" else None
        self._outputs = [_pinned((n, n)) for _ in range(return_capacity)]
        self.pinned_bytes = sum(z.nbytes for z in self._outputs)+(self._hc.nbytes if self._hc is not None else 0)
        self.pinned_alloc_s = time.perf_counter()-t
        self._sx = [cp.empty((rows, n), np.float32) for _ in range(2)]
        self._sc = [cp.empty((rows, n), np.float32) for _ in range(2)]
        self._fill = cp.cuda.Stream(non_blocking=True)
        self._drain = cp.cuda.Stream(non_blocking=True)
        self.h2d_bytes = self.d2h_bytes = 0
        self._pre = jax.jit(_pre)
        self._post = jax.jit(_post)
        self._blockf = jax.jit(_block, donate_argnums=(6, 7))
        self._blocks_f = jax.jit(_block_screen, donate_argnums=(6, 7, 10, 11, 12))
        self._screen_final = jax.jit(_screen_final)
        self._init_block = jax.jit(_init_block, donate_argnums=(1, 2))
        self._init_final = jax.jit(_init_final)
        self._validate_pq = jax.jit(_validate_pq)
        self._gA = jax.jit(_gA, donate_argnums=(5, 6, 7, 8))
        self._gB = jax.jit(_gB, donate_argnums=(3,))
        self._gC = jax.jit(_gC, donate_argnums=(4, 5))
        self._gD = jax.jit(_gD, donate_argnums=(9, 10, 11))
        self._gfinal = jax.jit(_gfinal)
        self._row_scale = jax.jit(_row_scale); self._col_scale = jax.jit(_col_scale)
        self._deficits = jax.jit(_deficits)
        self._residuals = BlockedResiduals()
        # warm every executable on the installed warm-up problem (zero cost, uniform marginals)
        self._points = None
        p = np.full(n, np.float32(1/n), np.float32)
        if cost_source == "host":
            self._hc.fill(0)
            warm = dict(cost=self._hc)
        else:
            z = np.zeros((n, 2), np.float32)
            warm = dict(points=(z, z))
        self._stage(warm, p, p)
        st = self._start()
        st, _ = self._segment(st, 2, True, self._outputs[0], screen=True)
        if self.accuracy == "relative_residuals":
            self._residual_check(self._outputs[0], st)
        else:
            self._assess(self._outputs[0], st)
        cp.cuda.Device().synchronize()
        self.h2d_bytes = self.d2h_bytes = 0
        self.preparation_s = time.perf_counter()-t0

    # ---------------------------------------------------------------- staging and start
    def _stage(self, data, p, q):
        n = self.n
        if self.cost_source == "host":
            cost = data["cost"]
            if not isinstance(cost, np.ndarray) or cost.shape != (n, n) or cost.dtype != np.float32 or not cost.flags.c_contiguous:
                raise ValueError("cost must be a C-contiguous float32 (n, n) array")
            if cost is not self._hc:
                np.copyto(self._hc, cost)
        else:
            xs, xt = data["points"]
            xs = np.ascontiguousarray(xs, np.float32); xt = np.ascontiguousarray(xt, np.float32)
            a2, b2 = host_squared_norms(xs, xt)
            self._points = tuple(cp.asarray(z) for z in (xs, xt, a2, b2))
            self._cmax = self._generated_max()
        for z in (p, q):
            if not isinstance(z, np.ndarray) or z.shape != (n,) or z.dtype != np.float32:
                raise ValueError("p, q must be float32 (n,) arrays")
        self._p, self._q = jnp.asarray(p), jnp.asarray(q)

    def _generated_max(self):
        xs_d, xt_d, a2_d, b2_d = self._points
        m = cp.float32(0); buf = self._sc[0]
        for (i0, i1) in self.blocks:
            generate_block(buf[:i1-i0], xs_d, xt_d, a2_d, b2_d, i1-i0, self.n, i0, 1.0, 0)
            m = cp.maximum(m, buf[:i1-i0].max())
        cmax = float(m.get())
        if not (np.isfinite(cmax) and cmax > 0):
            cmax = 1.0  # zero warm-up problem only; a real instance has cmax > 0
        return np.float32(cmax)

    def _fill_block(self, s, b, x_host, x_zero, need_x=True, need_c=True, wait=None):
        i0, i1 = self.blocks[b]; mb = i1-i0
        with self._fill:
            if wait is not None:
                self._fill.wait_event(wait)
            if need_x:
                if x_zero:
                    cp.cuda.runtime.memsetAsync(self._sx[s].data.ptr, 0, mb*self.n*4, self._fill.ptr)
                else:
                    self._sx[s][:mb].set(x_host[i0:i1], stream=self._fill); self.h2d_bytes += mb*self.n*4
            if need_c:
                if self.cost_source == "host":
                    self._sc[s][:mb].set(self._hc[i0:i1], stream=self._fill); self.h2d_bytes += mb*self.n*4
                else:
                    xs_d, xt_d, a2_d, b2_d = self._points
                    generate_block(self._sc[s][:mb], xs_d, xt_d, a2_d, b2_d, mb, self.n, i0, self._cmax, 1)
            return self._fill.record()

    def _views(self, s, b):
        i0, i1 = self.blocks[b]; mb = i1-i0
        return (jax.dlpack.from_dlpack(self._sx[s][:mb], copy=False),
                jax.dlpack.from_dlpack(self._sc[s][:mb], copy=False))

    def _start(self):
        """Validation and the installed centered start, one pass over the cost."""
        n, B = self.n, self.nblocks
        rowv = jnp.zeros(n, f32); colp = jnp.zeros((B, n), f32); ok = []
        ev = [None, None]; ev[0] = self._fill_block(0, 0, None, False, need_x=False)
        for b in range(B):
            if b+1 < B:
                ev[(b+1) % 2] = self._fill_block((b+1) % 2, b+1, None, False, need_x=False)
            ev[b % 2].synchronize()
            _, cb = self._views(b % 2, b)
            rowv, colp, okb = self._init_block(cb, rowv, colp, np.int32(self.blocks[b][0]), np.int32(b))
            ok.append(okb); jax.block_until_ready(rowv)
        with jax.enable_x64():
            pq = bool(self._validate_pq(self._p, self._q))
        if not (pq and bool(jnp.all(jnp.stack(ok)))):
            raise ValueError("inputs must be finite, nonnegative, with positive exactly equal marginal mass")
        return self._init_final(rowv, colp, self._p, self._q, self.regularization,
                                np.float32(self._step_norm))

    # ---------------------------------------------------------------- one segment of updates
    def _segment(self, state, steps, first, x_host, screen=True):
        n, B, mu = self.n, self.nblocks, self.regularization
        u, v, r, c, rb, cb, tau, sigma, k = state
        rp = jnp.zeros(self._rp_shape, f32); cpp = jnp.zeros(self._cp_shape, f32)
        if screen:
            srow = jnp.zeros(n, f32); scol = jnp.zeros((B, n), f32); sscal = jnp.zeros((B, 3), f32)
        items = steps*B
        drain_ev = [None]*B; pending = deque(); fev = [None, None]
        fev[0] = self._fill_block(0, 0, x_host, first)
        for item in range(items):
            it, b = divmod(item, B); s = item % 2
            if b == 0:
                if it > 0:
                    r, c, rb, cb, tau, sigma, k = self._post(rp, cpp, r, c, tau, sigma, mu, k)
                u, v = self._pre(u, v, rb, cb, self._p, self._q, sigma)
                screen_now = screen and it == steps-1
            if item+1 < items and B > 1:  # prefetch; with one block it would read rows not yet drained
                it2, b2 = divmod(item+1, B)
                fev[(item+1) % 2] = self._fill_block((item+1) % 2, b2, x_host, first and it2 == 0,
                                                     wait=drain_ev[b2])
            fev[s].synchronize()
            xb, cbk = self._views(s, b)
            i0 = np.int32(self.blocks[b][0]); t0 = np.int32(self.blocks[b][0]//BR)
            if screen_now:
                xn, rp, cpp, srow, scol, sscal = self._blocks_f(xb, cbk, u, v, tau, mu, rp, cpp, i0, t0,
                                                                srow, scol, sscal, np.int32(b))
            else:
                xn, rp, cpp = self._blockf(xb, cbk, u, v, tau, mu, rp, cpp, i0, t0)
            xn.block_until_ready()
            del xb, cbk
            lo, hi = self.blocks[b]
            with self._drain:
                xc = cp.from_dlpack(xn)
                xc.get(out=x_host[lo:hi], stream=self._drain, blocking=False)
                e = self._drain.record()
            self.d2h_bytes += (hi-lo)*n*4
            drain_ev[b] = e; pending.append((e, xn, xc))
            if item+1 < items and B == 1:  # single block: refill only behind this update's drain
                fev[(item+1) % 2] = self._fill_block((item+1) % 2, 0, x_host, False, wait=e)
            while len(pending) > 3:
                pending.popleft()[0].synchronize()
        r, c, rb, cb, tau, sigma, k = self._post(rp, cpp, r, c, tau, sigma, mu, k)
        self._drain.synchronize(); pending.clear()
        scr = self._screen_final(srow, scol, sscal, self._p, self._q, u, v, mu) if screen else None
        return (u, v, r, c, rb, cb, tau, sigma, k), scr

    # ---------------------------------------------------------------- tiled float64 gate
    def _pass(self, x_host, need_c, fn):
        B = self.nblocks; ev = [None, None]
        ev[0] = self._fill_block(0, 0, x_host, False, need_c=need_c)
        for b in range(B):
            if b+1 < B:
                ev[(b+1) % 2] = self._fill_block((b+1) % 2, b+1, x_host, False, need_c=need_c)
            ev[b % 2].synchronize()
            xb, cb = self._views(b % 2, b)
            out = fn(b, np.int32(self.blocks[b][0]), xb, cb)
            jax.block_until_ready(out)
            del xb, cb

    def _assess(self, x_host, state):
        n = self.n
        with jax.enable_x64():
            p = self._p.astype(f64); q = self._q.astype(f64)
            u = (-state[0]).astype(f64); v = (-state[1]).astype(f64)
            reg = jnp.asarray(np.float64(self.regularization), f64)
            S = dict(R=jnp.zeros(n, f64), CC=jnp.zeros(n, f64), PR=jnp.zeros(n, f64), acc=jnp.zeros(6, f64).at[5].set(jnp.inf))

            def A(b, i0, xb, cb):
                S["R"], S["CC"], S["PR"], S["acc"] = self._gA(xb, cb, u, v, i0, S["R"], S["CC"], S["PR"], S["acc"])
                return S["acc"]
            self._pass(x_host, True, A)
            rs = self._row_scale(p, S["PR"])
            S["SCOL"] = jnp.zeros(n, f64)

            def Bf(b, i0, xb, cb):
                S["SCOL"] = self._gB(xb, rs, i0, S["SCOL"]); return S["SCOL"]
            self._pass(x_host, False, Bf)
            cs = self._col_scale(q, S["SCOL"])
            S["ZR"] = jnp.zeros(n, f64); S["ZC"] = jnp.zeros(n, f64)

            def Cf(b, i0, xb, cb):
                S["ZR"], S["ZC"] = self._gC(xb, rs, cs, i0, S["ZR"], S["ZC"]); return S["ZC"]
            self._pass(x_host, False, Cf)
            dp, dq, mass, add, valid = self._deficits(p, q, S["ZR"], S["ZC"])
            S["RR"] = jnp.zeros(n, f64); S["RC"] = jnp.zeros(n, f64); S["accD"] = jnp.zeros(3, f64)

            def Df(b, i0, xb, cb):
                S["RR"], S["RC"], S["accD"] = self._gD(xb, cb, rs, cs, dp, dq, mass, add, i0, S["RR"], S["RC"], S["accD"])
                return S["accD"]
            self._pass(x_host, True, Df)
            out = jax.device_get(self._gfinal(p, q, u, v, reg, S["R"], S["CC"], S["acc"], S["RR"], S["RC"], S["accD"], valid))
        result = {k: bool(z) if k in ("gate_pass", "arithmetic_valid") else float(z) for k, z in out.items()}
        result.update(numerical_float64=True, exact_arithmetic=False, backend="GPU f64 tiled streamed assessor")
        return result

    # ---------------------------------------------------------------- tiled float64 residuals
    def _residual_check(self, x_host, state):
        """e-stop-res of (plan, y) in two passes over the iteration's row blocks.

        y = (state[0], state[1]) is the OCS dual (the negated returned
        potentials).  Each pass streams the plan rows from the pinned plan and
        the cost rows (H2D or generated), as one sweep of the iteration does.
        """
        def sweep(fn):
            self._pass(x_host, True, lambda b, i0, xb, cb: fn(i0, xb, cb))
        with jax.enable_x64():
            result = self._residuals.evaluate(sweep, self._p, self._q, state[0], state[1],
                                              np.float64(self.regularization), tol=TOLERANCE)
        result.update(backend="GPU f64 tiled streamed residuals")
        return result

    # ---------------------------------------------------------------- public solve
    def solve(self, cost=None, p=None, q=None, *, points=None, trace=None):
        start = time.perf_counter()
        if self._used >= self.return_capacity:
            raise RuntimeError("prepared output capacity exhausted")
        slot = self._used; self._used += 1
        x = self._outputs[slot]
        self.h2d_bytes = self.d2h_bytes = 0
        t = time.perf_counter()
        self._stage(dict(cost=cost) if self.cost_source == "host" else dict(points=points), p, q)
        record = dict(host_staging_s=time.perf_counter()-t, events=[], cost_source=self.cost_source,
                      block_rows=self.block_rows, nblocks=self.nblocks)
        if self.cost_source == "points":
            record["generated_cost_max"] = float(self._cmax)
        t = time.perf_counter(); state = self._start(); jax.block_until_ready(state)
        record["validate_and_initialize_s"] = time.perf_counter()-t
        target = 0; gate = {}; first = True
        residual_mode = self.accuracy == "relative_residuals"
        record["accuracy_criterion"] = self.accuracy
        while target < self.max_iterations:
            steps = min(100, self.max_iterations-target); target += steps
            t = time.perf_counter()
            h0, d0 = self.h2d_bytes, self.d2h_bytes
            state, scr = self._segment(state, steps, first, x, screen=not residual_mode)
            first = False
            event = dict(iterations=target, update_s=time.perf_counter()-t,
                         h2d_bytes=self.h2d_bytes-h0, d2h_bytes=self.d2h_bytes-d0)
            if residual_mode:
                t = time.perf_counter(); h0 = self.h2d_bytes
                gate = self._residual_check(x, state)
                event.update(residuals=gate, residual_check_s=time.perf_counter()-t,
                             residual_h2d_bytes=self.h2d_bytes-h0)
                if not gate["finite"]:
                    raise ArithmeticError("nonfinite quadratic OT residual check")
                record["events"].append(event)
                if trace is not None:
                    trace(target, state, x, event)
                if gate["residual_pass"]:
                    break
                continue
            t = time.perf_counter(); screen = np.asarray(scr)
            event.update(screen_s=time.perf_counter()-t, marginal=float(screen[0]), raw_gap=float(screen[1]),
                         screen_primal=float(screen[2]), screen_dual=float(screen[3]))
            if not np.isfinite(screen).all():
                raise ArithmeticError("nonfinite quadratic OT screen")
            if (screen[0] <= 1e-3 and abs(screen[1]) <= 1e-3) or target == self.max_iterations:
                t = time.perf_counter(); h0 = self.h2d_bytes
                gate = self._assess(x, state)
                event.update(gate=gate, common_check_s=time.perf_counter()-t, gate_h2d_bytes=self.h2d_bytes-h0)
            record["events"].append(event)
            if trace is not None:
                trace(target, state, x, event)
            if event.get("gate", {}).get("gate_pass"):
                break
        if not residual_mode:
            gate = dict(gate, accuracy_criterion="marginal_bracket")
        if not _criterion_passed(gate):
            record["complete_warm_s"] = time.perf_counter()-start
            raise StreamedOTConvergenceError(target, gate, record)
        t = time.perf_counter()
        u = np.negative(np.asarray(state[0])); v = np.negative(np.asarray(state[1]))
        x.setflags(write=False)
        record.update(device_return_s=time.perf_counter()-t, output_slot=slot, iterations=target,
                      total_h2d_bytes=self.h2d_bytes, total_d2h_bytes=self.d2h_bytes)
        record["complete_warm_s"] = time.perf_counter()-start
        return StreamedOTResult(x, u, v, _freeze(gate), _freeze(record))
