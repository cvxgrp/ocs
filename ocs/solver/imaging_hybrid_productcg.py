"""Product-CG variant of the PDHG-ADMM imaging hybrid (imaging_hybrid_tight), 2026-10-27.

Development only. Everything is the tight hybrid's: the own zero-start PDHG parent, the split
q = Dx, the shrink and multiplier updates, the candidate, the assessment and the acceptance. The
one change is how the ADMM x-update solves

    (F^T F + beta D^T D) x = F^T b + beta D^T (q - v).

The tight hybrid applies F^T F through its Fourier-diagonal form (the sampling symbol multiplied
in the rfft basis), applies D^T D as a fused stencil, and preconditions CG with the analytic
inverse of the periodic Laplacian-plus-mask symbol. Here the normal operator is applied ONLY as
products with F, F^T, D and D^T, the same forward and adjoint maps the PDHG phase uses (F: rfft
and frequency gather, F^T: scatter and irfft, D: forward differences, D^T: their adjoint). The
CG preconditioner is either none (``preconditioner='none'``) or the inverse of a diagonal
estimated from Rademacher probes of the same normal operator (``'jacobi'``), so the normal
operator is reached only through products. The rank-one mean term of the tight version, which
fixes the known constant null direction of a no-DC problem, is kept unchanged. It applies no
operator, but it comes from the operators' known structure (below).
The CG iteration cap is a constructor argument (the tight version's 256 is too small without
the analytic preconditioner). The nominal tolerance 1e-6 and the actual-residual refusal 1e-4
are unchanged.

STRUCTURE-USING (Miria, 2026-12-08).  The rank-one term z.mean() in the
x-update fixes the constant null direction that is known from the no-DC structure of F and D,
not found from products, and the class inherits the tight hybrid's structure-using paths
(imaging_hybrid_tight).  The normal operator itself is applied by products.  The operator-only
contract of the paper does not cover this class.  It was named OperatorOnlyHybrid (module
imaging_hybrid_oponly) until 2026-12-08, and was renamed because it is not operator only.
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from .imaging_hybrid_tight import HybridImaging


class ProductCGHybrid(HybridImaging):
    """PDHG followed by ADMM for the no-DC imaging model, structure-using (see the module docstring)."""

    #: Not covered by the operator-only contract (the rank-one null-direction term).
    structure_using = True

    def __init__(self, shape, idx, b, *, lam=.02, slab_bytes=256 << 20, preconditioner='none',
                 cg_limit=4096, probes=32, accuracy=None, tol=1e-3):
        if preconditioner not in ('none', 'jacobi'):
            raise ValueError("preconditioner must be 'none' or 'jacobi'")
        self.preconditioner = preconditioner
        self._product_cg_limit = int(cg_limit)
        self._probes = int(probes)
        self._precond_inv = None
        self.probe_applications = 0
        super().__init__(shape, idx, b, lam=lam, slab_bytes=slab_bytes, accuracy=accuracy, tol=tol)
        self.cg_limit = self._product_cg_limit

    def _build_admm(self):
        # Rebuild the parent's ADMM pieces (split slabs, shrink update), then replace the
        # normal operator, its preconditioner and CG.
        super()._build_admm()
        D, H, W = self.shape
        n, k, nh = self.n, self.k, self.n // 2 + 1
        beta, tol, limit = self.beta, self.cg_tolerance, self._product_cg_limit

        def F(z, ops):                  # forward data map, as in StreamingImaging.dual_data
            half, flip, _ = ops
            zz = jnp.fft.rfft(z, norm='ortho')[half]
            return jnp.concatenate((zz.real, jnp.where(flip, -zz.imag, zz.imag)))

        def FT(u, ops):                 # its adjoint, as in StreamingImaging.data_adjoint
            half, flip, weight = ops
            imag = jnp.where(flip, -u[k:], u[k:])
            s = jnp.zeros(nh, jnp.complex64).at[half].add((u[:k] + 1j * imag) * weight)
            return jnp.fft.irfft(s, n=n, norm='ortho')

        def Dfwd(z):                    # forward differences, unit spacing, Neumann
            v = z.reshape(D, H, W)
            gx = jnp.pad(v[1:] - v[:-1], ((0, 1), (0, 0), (0, 0)))
            gy = jnp.pad(v[:, 1:] - v[:, :-1], ((0, 0), (0, 1), (0, 0)))
            gz = jnp.pad(v[:, :, 1:] - v[:, :, :-1], ((0, 0), (0, 0), (0, 1)))
            return jnp.stack((gx, gy, gz), -1)

        def Dadj(w):                    # adjoint of Dfwd, as in StreamingImaging's adj
            vx = w[..., 0].at[-1].set(0)
            vy = w[..., 1].at[:, -1].set(0)
            vz = w[..., 2].at[:, :, -1].set(0)
            out = jnp.pad(vx[:-1], ((1, 0), (0, 0), (0, 0))) - vx
            out += jnp.pad(vy[:, :-1], ((0, 0), (1, 0), (0, 0))) - vy
            out += jnp.pad(vz[:, :, :-1], ((0, 0), (0, 0), (1, 0))) - vz
            return out.ravel()

        def action(z, ops):
            # Same constant-direction term as the tight version; exact rhs has zero mean.
            return FT(F(z, ops), ops) + beta * Dadj(Dfwd(z)) + z.mean()

        def precondition(r, inv):
            return r * inv

        def cg(rhs, x, ops, inv):
            nb = jnp.linalg.norm(rhs); den = jnp.maximum(nb, jnp.finfo(jnp.float32).tiny)
            r = rhs - action(x, ops); z = precondition(r, inv); p = z; rz = r @ z

            def cond(s): return (s[4] < limit) & (jnp.linalg.norm(s[1]) > tol * den)

            def body(s):
                x, r, p, rz, it = s; ap = action(p, ops); pap = p @ ap
                alpha = jnp.where(pap > 0, rz / pap, jnp.float32(jnp.nan))
                x = x + alpha * p; r = r - alpha * ap; z = precondition(r, inv); rzn = r @ z
                p = z + (rzn / rz) * p
                return x, r, p, rzn, it + 1
            x, r, p, rz, it = lax.while_loop(cond, body, (x, r, p, rz, jnp.int32(0)))
            return x, it, jnp.linalg.norm(r) / den, jnp.linalg.norm(rhs - action(x, ops)) / den

        self.cg = jax.jit(cg, donate_argnums=(0, 1))
        self.normal_products = jax.jit(action)
        self.F_products, self.FT_products = jax.jit(F), jax.jit(FT)
        self.D_products, self.DT_products = jax.jit(Dfwd), jax.jit(Dadj)

        def probe(key, ops):
            z = jax.random.rademacher(key, (n,), dtype=jnp.float32)
            return z * action(z, ops)
        self._probe = jax.jit(probe)

    def _ops(self):
        idx = self.idx
        half = np.minimum(idx, self.n - idx).astype(np.int32)
        endpoint = (half == 0) | ((self.n % 2 == 0) & (half == self.n // 2))
        return (jnp.asarray(half), jnp.asarray(idx > self.n // 2),
                jnp.asarray(np.where(endpoint, np.float32(1), np.float32(.5))))

    def _preconditioner(self, ops):
        if self.preconditioner == 'none':
            return jnp.ones(self.n, jnp.float32)
        if self._precond_inv is None:
            acc = jnp.zeros(self.n, jnp.float32)
            keys = jax.random.split(jax.random.PRNGKey(0), self._probes)
            for key in keys:
                acc = acc + self._probe(key, ops)
            self.probe_applications += self._probes
            d = np.asarray(acc / self._probes)
            inv = np.where(d > 0, 1. / np.maximum(d, np.finfo(np.float32).tiny), 1.).astype(np.float32)
            self.preconditioner_diagonal_stats = dict(min=float(d.min()), max=float(d.max()),
                                                      mean=float(d.mean()), nonpositive=int((d <= 0).sum()))
            self._precond_inv = inv
        return jnp.asarray(self._precond_inv)

    def _resume(self, state):
        x, q, v = state
        assert self._admm is None
        idx = jnp.asarray(self.idx.astype(np.int32)); b = jnp.asarray(self.b)
        ftb = self.data_adjoint(b, idx)
        ops = self._ops()
        inv = self._preconditioner(ops)
        # Same tuple layout as the parent: the 'sym' slot carries the product operands.
        self._admm = (jnp.asarray(x), q, v, ftb, ops, inv)
        jax.block_until_ready((self._admm[0], ftb, ops, inv))

    def _park(self):
        x, q, v, ftb, ops, inv = self._admm
        host = np.array(x, copy=True)
        for arr in (x, ftb, inv, *ops):
            arr.delete()
        self._admm = None
        return host, q, v
