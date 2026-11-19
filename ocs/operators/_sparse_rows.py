"""A sparse matrix applied to the rows of a block, for structured operators.

``SparseRows`` holds the nonzeros of A in compressed-row form and computes
A X, with X having K columns.  On an NVIDIA GPU a Pallas (Triton) kernel forms
it, one program per row of A and tile of K lanes; on any other device, the same
sum runs through XLA gathers and a segment sum.  The two agree up to the order
of the additions.  Derivatives always go through the XLA form, since a kernel
has no derivative rule and the map is linear.  ``jax.linear_transpose`` reads the
program itself and has no rule for a kernel, so it takes execution="xla" or the
operator's own adjoint.
"""
from __future__ import annotations

import functools

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

# A kernel holds one tile of a row in registers.
_MAX_TILE = 1024
# Above this fraction of nonzeros, a dense matrix product is the better choice.
SPARSE_DENSITY = 0.1


def sparse_enough(A):
    """A concrete, finite matrix with few enough nonzeros to apply through them."""
    return bool(np.all(np.isfinite(A))) and np.count_nonzero(A) <= SPARSE_DENSITY * A.size


def _rows_kernel(ptr_ref, idx_ref, val_ref, src_ref, out_ref, *, block, width):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu

    row, tile = pl.program_id(0), pl.program_id(1)
    start = tile * block
    mask = start + jnp.arange(block) < width
    end = ptr_ref[row + 1]

    def body(state):
        j, total = state
        lanes = plgpu.load(src_ref.at[idx_ref[j], pl.ds(start, block)], mask=mask, other=0.0)
        return j + 1, total + val_ref[j] * lanes

    _, total = lax.while_loop(lambda s: s[0] < end, body,
                              (ptr_ref[row], jnp.zeros(block, src_ref.dtype)))
    plgpu.store(out_ref.at[row, pl.ds(start, block)], total, mask=mask)


def _rows_call(rows, K, dtype, interpret):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu

    block = int(min(pl.next_power_of_2(K), _MAX_TILE))
    return pl.pallas_call(
        functools.partial(_rows_kernel, block=block, width=K),
        out_shape=jax.ShapeDtypeStruct((rows, K), dtype), grid=(rows, (K + block - 1) // block),
        interpret=interpret, name="ocs_sparse_rows",
        compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=1))


@functools.lru_cache(maxsize=1)
def kernels_available():
    """Whether this process's device compiles and runs a kernel.  Tried once."""
    try:
        device = jax.devices()[0]
        if device.platform != "gpu":
            return False
        from ..transport._pallas_compat import ensure_pallas_device
        ensure_pallas_device(device)
        out = _rows_call(1, 1, jnp.float32, False)(
            jnp.asarray([0, 1], jnp.int32), jnp.asarray([0], jnp.int32),
            jnp.asarray([2.0], jnp.float32), jnp.asarray([[3.0]], jnp.float32))
        return float(out[0, 0]) == 6.0
    except Exception:
        return False


def _xla_rows(X, ptr, idx, val):
    rows = ptr.shape[0] - 1
    owner = jnp.repeat(jnp.arange(rows), jnp.diff(ptr), total_repeat_length=idx.shape[0])
    return jax.ops.segment_sum(val.astype(X.dtype)[:, None] * X[idx], owner,
                               num_segments=rows, indices_are_sorted=True)


class SparseRows:
    """A X for a concrete matrix A, X with K columns.  ``execution`` is "auto"
    (a kernel where one runs, else XLA), "xla", "pallas", or "interpret", which
    runs the kernel in JAX's interpreter on any device, for tests."""

    def __init__(self, A, K, execution="auto"):
        rows, cols = np.nonzero(A)                      # sorted by row, then column
        self.ptr = jnp.asarray(np.searchsorted(rows, np.arange(A.shape[0] + 1)), jnp.int32)
        self.idx = jnp.asarray(cols, jnp.int32)
        self.val = jnp.asarray(A[rows, cols], jnp.float32)
        self.rows, self.K = A.shape[0], K
        if execution == "auto":
            execution = "pallas" if kernels_available() else "xla"
        self.execution = execution
        self._calls = {}

        @jax.custom_jvp
        def on_device(X, ptr, idx, val):
            return lax.platform_dependent(X, ptr, idx, val, cuda=self._kernel, default=_xla_rows)

        @on_device.defjvp
        def tangent(primals, tangents):
            X, ptr, idx, val = primals
            return on_device(X, ptr, idx, val), _xla_rows(tangents[0], ptr, idx, val)

        # Under jit the compiler picks the branch for the device the arrays are on.
        # An eager platform_dependent would pick it for the default device.
        self._on_device = jax.jit(on_device)

    def _kernel(self, X, ptr, idx, val, interpret=False):
        # One kernel per precision: the certificates evaluate the same products in float64.
        key = (X.dtype, interpret)
        if key not in self._calls:
            self._calls[key] = _rows_call(self.rows, self.K, X.dtype, interpret)
        return self._calls[key](ptr, idx, val.astype(X.dtype), X)

    def __call__(self, X):
        X = X.astype(jnp.result_type(X.dtype, jnp.float32))
        if self.execution == "xla":
            return _xla_rows(X, self.ptr, self.idx, self.val)
        if self.execution == "interpret":
            return self._kernel(X, self.ptr, self.idx, self.val, interpret=True)
        return self._on_device(X, self.ptr, self.idx, self.val)
