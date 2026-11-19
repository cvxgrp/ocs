"""Resident TV multiplier and cached RHS for the qualified f32 hybrid.

The ADMM equations, CG stopping/refusal and candidate assessment are inherited.
Only q-v's adjoint is needed by the next x update. Assemble that RHS immediately
after the slab prox, then discard q; retain v on device between assessments.
The second parked state field is a cached RHS, distinguished from the initial
q by its shape. This separate development path is not in selected 0.3.7.
"""
import math

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

from .imaging_hybrid_tight import HybridImaging as StreamedHybrid


class ResidentHybrid(StreamedHybrid):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        shape = (self.T, self.shape[1], self.shape[2], 3)
        self._slice_v = jax.jit(lambda v, lo: lax.dynamic_slice(
            v, (lo, 0, 0, 0), shape))
        self._put_v = jax.jit(lambda v, lo, slab: lax.dynamic_update_slice(
            v, slab, (lo, 0, 0, 0)), donate_argnums=(0,))

    def _resume(self, state):
        x, q_or_rhs, v = state
        assert self._admm is None
        idx = jnp.asarray(self.idx.astype(np.int32))
        ftb = self.data_adjoint(jnp.asarray(self.b), idx)
        sym = jnp.asarray(self._engine.sym2_host, dtype=jnp.float32)
        inv = jnp.asarray(self._inverse_symbol())
        v_device = jnp.asarray(v)
        if q_or_rhs.shape == (self.n,):
            rhs = jnp.asarray(q_or_rhs)
        else:
            if q_or_rhs.shape != (*self.shape, 3):
                raise ValueError('initial q or parked RHS shape required')
            rhs = jnp.array(ftb, copy=True)
            prev = jnp.zeros(self.shape[1:], jnp.float32)
            for s in range(self.ns):
                lo = s*self.T
                val, prev = self.rhs_slab(
                    jnp.asarray(q_or_rhs[lo:lo+self.T]),
                    self._slice_v(v_device, jnp.int32(lo)), prev,
                    last=s == self.ns-1)
                rhs = self.admm_add(rhs, jnp.int32(lo*self.shape[1]*self.shape[2]),
                                    val.ravel())
        self._admm = (jnp.asarray(x), v_device, ftb, sym, inv, rhs)
        jax.block_until_ready(self._admm)

    def _advance_admm(self):
        x, v, ftb, sym, inv, rhs = self._admm
        x, it, recursive, true = self.cg(rhs, x, sym, inv)
        it, recursive, true = int(it), float(recursive), float(true)
        self.cg_history.append(dict(iterations=it, recursive=recursive, true=true))
        if not math.isfinite(true) or true > 1e-4:
            raise FloatingPointError('ADMM actual inner residual unresolved')
        rhs = jnp.array(ftb, copy=True)
        prev = jnp.zeros(self.shape[1:], jnp.float32)
        for s in range(self.ns):
            lo = s*self.T
            old_v = self._slice_v(v, jnp.int32(lo))
            # The inherited prox does not read q; it accepts that argument for
            # donation only. Keep its exact compiled arithmetic boundary.
            q, new_v = self.admm_update(x, jnp.empty_like(old_v), old_v,
                                        jnp.int32(lo), last=s == self.ns-1)
            val, prev = self.rhs_slab(q, new_v, prev, last=s == self.ns-1)
            rhs = self.admm_add(rhs, jnp.int32(lo*self.shape[1]*self.shape[2]),
                                val.ravel())
            v = self._put_v(v, jnp.int32(lo), new_v)
        self._admm = (x, v, ftb, sym, inv, rhs)
        jax.block_until_ready((x, v, rhs))

    def _park(self):
        x, v, ftb, sym, inv, rhs = self._admm
        state = (np.array(x, copy=True), np.array(rhs, copy=True),
                 np.array(v, copy=True))
        for array in (x, v, ftb, sym, inv, rhs):
            array.delete()
        self._admm = None
        return state
