"""The two products of ``BinPack`` as tiled Pallas kernels.

One program per tile of X reads each entry once, and partial sums are combined
afterwards, so the result is deterministic and no atomics are used.  For a few
resources, the kernel loops over them.  A BinPack keeps its class, which the
compiler checks for, and the iteration, equilibration, and stopping test stay
the compiled family's.

    op = ocs.experimental.binpack_kernel(ocs.BinPack(R, B))

GPU only.  ``interpret=True`` runs on any device, for tests.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp


def _forward_kernel(r_ref, x_ref, sums_ref, usage_ref, *, tasks, bins, br, bc, resources):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu
    it, ib = pl.program_id(0), pl.program_id(1)
    rows, cols = it * br + jnp.arange(br), ib * bc + jnp.arange(bc)
    mask = (rows[:, None] < tasks) & (cols[None, :] < bins)
    tile = plgpu.load(x_ref.at[rows[:, None], cols[None, :]], mask=mask, other=0.0)
    sums_ref[it, ib, jnp.arange(br)] = jnp.sum(tile, axis=1)
    for k in range(resources):
        demand = plgpu.load(r_ref.at[k, rows], mask=rows < tasks, other=0.0)
        usage_ref[it, ib, k, jnp.arange(bc)] = jnp.sum(demand[:, None] * tile, axis=0)


def _adjoint_kernel(r_ref, u_ref, w_ref, x_ref, *, tasks, bins, br, bc, resources):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu
    it, ib = pl.program_id(0), pl.program_id(1)
    rows, cols = it * br + jnp.arange(br), ib * bc + jnp.arange(bc)
    mask = (rows[:, None] < tasks) & (cols[None, :] < bins)
    row_mask, col_mask = rows < tasks, cols < bins
    total = plgpu.load(u_ref.at[rows], mask=row_mask, other=0.0)[:, None] + jnp.zeros((1, bc), x_ref.dtype)
    for k in range(resources):
        demand = plgpu.load(r_ref.at[k, rows], mask=row_mask, other=0.0)
        price = plgpu.load(w_ref.at[k, cols], mask=col_mask, other=0.0)
        total = total + demand[:, None] * price[None, :]
    plgpu.store(x_ref.at[rows[:, None], cols[None, :]], total, mask=mask)


def tiles(tasks, bins, entries=4096):
    """Tile (rows, columns): at most ``entries`` plan entries, whole grid dimensions where they fit."""
    from jax.experimental import pallas as pl
    bc = int(min(pl.next_power_of_2(bins), 128))
    br = int(min(pl.next_power_of_2(tasks), max(entries // bc, 1)))
    return br, bc


def binpack_kernel(op, *, interpret=False, entries=4096, num_warps=4):
    """Give a BinPack instance the kernels as its two products, and return it."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu
    if not interpret:
        from ..transport._pallas_compat import ensure_pallas_device
        ensure_pallas_device(jax.devices()[0])      # the RTX 5090, missing from JAX 0.11.1's table
    tasks, bins, resources = op.I, op.B, op.R
    br, bc = tiles(tasks, bins, entries)
    nr, nc = (tasks + br - 1) // br, (bins + bc - 1) // bc
    common = dict(interpret=interpret, compiler_params=plgpu.CompilerParams(num_warps=num_warps))
    shape = dict(tasks=tasks, bins=bins, br=br, bc=bc, resources=resources)
    calls = {}

    def forward(dtype):
        if ("f", dtype) not in calls:
            calls["f", dtype] = pl.pallas_call(
                functools.partial(_forward_kernel, **shape), grid=(nr, nc), name="ocs_binpack_forward",
                out_shape=(jax.ShapeDtypeStruct((nr, nc, br), dtype), jax.ShapeDtypeStruct((nr, nc, resources, bc), dtype)),
                **common)
        return calls["f", dtype]

    def adjoint(dtype):
        if ("a", dtype) not in calls:
            calls["a", dtype] = pl.pallas_call(
                functools.partial(_adjoint_kernel, **shape), grid=(nr, nc), name="ocs_binpack_adjoint",
                out_shape=jax.ShapeDtypeStruct((tasks, bins), dtype), **common)
        return calls["a", dtype]

    def matvec(x):
        sums, usage = forward(x.dtype)(op.Rmat.astype(x.dtype), x.reshape(tasks, bins))
        assigned = jnp.sum(sums, axis=1).reshape(-1)[:tasks]
        used = jnp.sum(usage, axis=0).transpose(1, 0, 2).reshape(resources, -1)[:, :bins]
        return jnp.concatenate([assigned, used.reshape(-1)])

    def rmatvec(y):
        u, w = y[:tasks], y[tasks:].reshape(resources, bins)
        return adjoint(y.dtype)(op.Rmat.astype(y.dtype), u, w).reshape(-1)

    op.matvec, op.rmatvec = matvec, rmatvec
    return op
