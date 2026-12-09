"""Product-CG ADMM x-update in the accepted billion-scale hybrid (ClippedResidentHybrid), 2026-10-27.

Development only, for one measurement. Everything is ClippedResidentHybrid's: the own zero-start PDHG
parent, the resident TV multiplier and cached right-hand side, the shrink and multiplier updates, the
check schedule, the guarded return clip, the assessment and the acceptance. The one change is the
x-update's conjugate gradient solve: the normal operator F^T F + beta D^T D (+ the tight version's
rank-one mean term) is applied only through products with F, F^T and the three components of D and
their adjoints, with no preconditioner, in place of the Fourier-diagonal action and the analytic
periodic-symbol preconditioner. D^T D is applied one gradient component at a time (the same map as
D^T(D z), without a 3N temporary). The nominal tolerance 1e-6 and the actual-residual refusal 1e-4 are
unchanged. The iteration cap per solve is a constructor argument.

STRUCTURE-USING (Miria, 2026-12-08): the rank-one mean term and the inherited hybrid paths use the
operators' known no-DC and Fourier structure (imaging_hybrid_tight).  The operator-only contract of
the paper does not cover this class.  It was ClippedResidentOperatorOnly (module
imaging_hybrid_clipped_oponly) until 2026-12-08, and was renamed because it is not operator only.
"""
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

from .imaging_hybrid_clipped import ClippedResidentHybrid


class ClippedResidentProductCG(ClippedResidentHybrid):
    def __init__(self, *args, cg_limit=16384, **kwargs):
        self._product_cg_limit = int(cg_limit)
        super().__init__(*args, **kwargs)
        self.cg_limit = self._product_cg_limit

    def _build_admm(self):
        super()._build_admm()
        D, H, W = self.shape
        n, k, nh = self.n, self.k, self.n // 2 + 1
        beta, tol, limit = self.beta, self.cg_tolerance, self._product_cg_limit

        def F(z, ops):                      # forward data map, as StreamingImaging.dual_data
            half, flip, _ = ops
            zz = jnp.fft.rfft(z, norm='ortho')[half]
            return jnp.concatenate((zz.real, jnp.where(flip, -zz.imag, zz.imag)))

        def FT(u, ops):                     # its adjoint, as StreamingImaging.data_adjoint
            half, flip, weight = ops
            imag = jnp.where(flip, -u[k:], u[k:])
            s = jnp.zeros(nh, jnp.complex64).at[half].add((u[:k] + 1j * imag) * weight)
            return jnp.fft.irfft(s, n=n, norm='ortho')

        def DtD(z):                         # sum over axes of D_a^T (D_a z), forward differences, Neumann
            v = z.reshape(D, H, W)
            out = jnp.zeros_like(v)
            for axis in range(3):
                g = jnp.diff(v, axis=axis)                       # D_a z (the zero last entry omitted)
                pad_lo = [(0, 0)] * 3; pad_lo[axis] = (1, 0)
                pad_hi = [(0, 0)] * 3; pad_hi[axis] = (0, 1)
                out = out + jnp.pad(g, pad_lo) - jnp.pad(g, pad_hi)   # D_a^T applied to g
            return out.ravel()

        def action(z, ops):
            return FT(F(z, ops), ops) + beta * DtD(z) + z.mean()

        def cg(rhs, x, ops, inv):
            nb = jnp.linalg.norm(rhs); den = jnp.maximum(nb, jnp.finfo(jnp.float32).tiny)
            r = rhs - action(x, ops); p = r; rz = r @ r

            def cond(s): return (s[4] < limit) & (jnp.linalg.norm(s[1]) > tol * den)

            def body(s):
                x, r, p, rz, it = s; ap = action(p, ops); pap = p @ ap
                alpha = jnp.where(pap > 0, rz / pap, jnp.float32(jnp.nan))
                x = x + alpha * p; r = r - alpha * ap; rzn = r @ r
                p = r + (rzn / rz) * p
                return x, r, p, rzn, it + 1
            x, r, p, rz, it = lax.while_loop(cond, body, (x, r, p, rz, jnp.int32(0)))
            return x, it, jnp.linalg.norm(r) / den, jnp.linalg.norm(rhs - action(x, ops)) / den

        self.cg = jax.jit(cg, donate_argnums=(0, 1))
        self.normal_products = jax.jit(action)

    def _ops(self):
        idx = np.asarray(self.idx)
        half = np.minimum(idx, self.n - idx).astype(np.int32)
        endpoint = (half == 0) | ((self.n % 2 == 0) & (half == self.n // 2))
        return (jnp.asarray(half), jnp.asarray(idx > self.n // 2),
                jnp.asarray(np.where(endpoint, np.float32(1), np.float32(.5))))

    def _resume(self, state):
        x, q_or_rhs, v = state
        assert self._admm is None
        idx = jnp.asarray(self.idx.astype(np.int32))
        ftb = self.data_adjoint(jnp.asarray(self.b), idx)
        ops = self._ops()
        inv = jnp.ones((), jnp.float32)      # no preconditioner
        v_device = jnp.asarray(v)
        if q_or_rhs.shape == (self.n,):
            rhs = jnp.asarray(q_or_rhs)
        else:
            if q_or_rhs.shape != (*self.shape, 3):
                raise ValueError('initial q or parked RHS shape required')
            rhs = jnp.array(ftb, copy=True)
            prev = jnp.zeros(self.shape[1:], jnp.float32)
            for s in range(self.ns):
                lo = s * self.T
                val, prev = self.rhs_slab(jnp.asarray(q_or_rhs[lo:lo + self.T]),
                                          self._slice_v(v_device, jnp.int32(lo)), prev,
                                          last=s == self.ns - 1)
                rhs = self.admm_add(rhs, jnp.int32(lo * self.shape[1] * self.shape[2]), val.ravel())
        # Same tuple layout as ResidentHybrid: the 'sym' slot carries the product operands.
        self._admm = (jnp.asarray(x), v_device, ftb, ops, inv, rhs)
        jax.block_until_ready(self._admm)

    def _park(self):
        x, v, ftb, ops, inv, rhs = self._admm
        state = (np.array(x, copy=True), np.array(rhs, copy=True), np.array(v, copy=True))
        for array in (x, v, ftb, inv, rhs, *ops):
            array.delete()
        self._admm = None
        return state
