"""The fixed-step iteration on matrix-variable flow as two Pallas kernels.

For the family

    minimize    sum_a phi((F 1)_a) + (mu/2) ||vec(F)||_2^2
    subject to  N F = H,  F >= 0,

with variable F in R^{E x K}, the iteration holds the flow x, the extrapolated
flow xbar, and the three dual blocks y_s, y_e, and y_p.  With the steps tau and
sigma of the compiled family, ``flow_step`` forms the standard solver's step
(``composite_pdhg._make_standard_solver``), two passes per iteration:

    node pass, one program per node and tile of lanes:
        y_e[v] <- y_e[v] + sigma_e[v] (sum over the arcs at v of N[v, a] xbar[a]) + sigma_e[v] l_e[v]
    (y_p, the arcs' piecewise-linear dual, by its prox in closed form, from the
     arc totals of the last arc pass)
    arc pass, one program per arc and tile of lanes:
        y_s[a] <- conjugate prox of mu/2 ||.||_2^2 at y_s[a] + sigma_s[a] xbar[a]
        g      <- y_s[a] + sum over the nodes at a of N[v, a] y_e[v] + y_p[a]
        x[a], xbar[a] <- max(x[a] - tau[a] g, 0), 2 max(x[a] - tau[a] g, 0) - x[a]
        total[a] <- sum of the row of xbar

The ridge is the identity term the examples write,
``ocs.ir.Term(ocs.Identity(n), ocs.SumSquares().scaled(mu))``, and its scale mu
is read from the block, never from an operator (2026-12-09: a ridge written
through ``ocs.Diagonal`` is refused, with the identity form named, rather than
reading the diagonal's entries).  N is applied only through its nonzeros, row
by row, a sparse product, and it is never formed.
Sums run in a different order from the plain path's, so values agree with it up
to rounding.  The dual blocks stay separate within a reporting block, so the
stacked dual is formed once per check.  The stopping test, its dual, the steps,
and the equilibration are the compiled family's.

    comp = prob.compile(pdhg_variant="standard", iteration_kernel=ocs.experimental.flow_step)

GPU only.  ``functools.partial(flow_step, interpret=True)`` runs on any device, for tests.
"""
from __future__ import annotations

import functools

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from ..operators.common import Identity
from ..operators.structured import CommoditySum, MultiCommodityFlow
from ..prox.base import _Scaled
from ..prox.library import Equality, NonNeg, PiecewiseLinearConvex, SumSquares


def _row(ref, row, start, block, mask, other=0.0):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu
    return plgpu.load(ref.at[row, pl.ds(start, block)], mask=mask, other=other)


def _sparse_row(ptr_ref, idx_ref, val_ref, src_ref, row, start, block, mask):
    end = ptr_ref[row + 1]

    def body(state):
        j, total = state
        return j + 1, total + val_ref[j] * _row(src_ref, idx_ref[j], start, block, mask)

    _, total = lax.while_loop(lambda s: s[0] < end, body,
                              (ptr_ref[row], jnp.zeros(block, src_ref.dtype)))
    return total


def _node_kernel(ptr_ref, idx_ref, val_ref, sigma_ref, l_ref, xbar_ref, ye_in, ye_ref, *, block, width):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu
    del ye_in                                       # aliased to the output
    v, tile = pl.program_id(0), pl.program_id(1)
    start = tile * block
    mask = start + jnp.arange(block) < width
    s = _row(sigma_ref, v, start, block, mask)
    forward = _sparse_row(ptr_ref, idx_ref, val_ref, xbar_ref, v, start, block, mask)
    value = _row(ye_ref, v, start, block, mask) + s * forward
    plgpu.store(ye_ref.at[v, pl.ds(start, block)], value + s * _row(l_ref, v, start, block, mask), mask=mask)


def _arc_kernel(ptr_ref, idx_ref, val_ref, tau_ref, sigma_ref, ye_ref, yp_ref, x_in, xbar_in, ys_in,
                x_ref, xbar_ref, ys_ref, total_ref, *, block, width, mu):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu
    del x_in, xbar_in, ys_in                        # aliased to the outputs
    a, tile = pl.program_id(0), pl.program_id(1)
    start = tile * block
    mask = start + jnp.arange(block) < width
    s = _row(sigma_ref, a, start, block, mask, other=1.0)
    v = _row(ys_ref, a, start, block, mask) + s * _row(xbar_ref, a, start, block, mask)
    ys = v - s * ((v / s) / (1.0 + (1.0 / s) * mu))  # Moreau, as _conjugate_prox forms it
    adjoint = _sparse_row(ptr_ref, idx_ref, val_ref, ye_ref, a, start, block, mask)
    x = _row(x_ref, a, start, block, mask)
    x_new = jnp.maximum(x - _row(tau_ref, a, start, block, mask) * (ys + adjoint + yp_ref[a]), 0.0)
    xbar_new = 2.0 * x_new - x
    plgpu.store(ys_ref.at[a, pl.ds(start, block)], ys, mask=mask)
    plgpu.store(x_ref.at[a, pl.ds(start, block)], x_new, mask=mask)
    plgpu.store(xbar_ref.at[a, pl.ds(start, block)], xbar_new, mask=mask)
    total_ref[a, tile] = jnp.sum(jnp.where(mask, xbar_new, 0.0))


def pwl_envelope(block):
    """The active pieces of max_j (s_j u + r_j) by increasing slope, and the kinks between them."""
    s, r = np.asarray(block.s, np.float64), np.asarray(block.r, np.float64)
    slopes, intercepts = [], []
    for sj, rj in zip(*(a[np.lexsort((r, s))] for a in (s, r))):
        if slopes and sj == slopes[-1]:             # sorted, so the larger intercept is this one
            slopes.pop(), intercepts.pop()
        while len(slopes) >= 2 and ((intercepts[-2] - rj) * (slopes[-1] - slopes[-2])
                                    <= (intercepts[-2] - intercepts[-1]) * (sj - slopes[-2])):
            slopes.pop(), intercepts.pop()          # the last piece is never the maximum
        slopes.append(sj), intercepts.append(rj)
    kinks = [(intercepts[j] - intercepts[j + 1]) / (slopes[j + 1] - slopes[j]) for j in range(len(slopes) - 1)]
    return np.float32(slopes), np.float32(kinks)


def pwl_conjugate_prox(slopes, kinks, v, s):
    """prox_{s f^*}(v) for the envelope above, in closed form: y is a slope on a piece
    and v - s u at the kink u, the same prox as the block's bisection."""
    y = jnp.full_like(v, slopes[0])
    for kink, slope in zip(kinks, slopes[1:]):
        y = jnp.minimum(jnp.maximum(y, v - s * kink), slope)
    return y


RIDGE_FORM = "ocs.ir.Term(ocs.Identity(n), ocs.SumSquares().scaled(mu))"


def _ridge_scale(op, block):
    """The scale mu of the ridge (mu/2) ||x||_2^2, read from its block.  The
    operator is only checked to be the identity: nothing is read from it."""
    if type(op) is not Identity:
        raise ValueError("flow_step takes the ridge as an identity term, %s, and reads nothing "
                         "from its operator. Write a ridge (1/2)||sqrt(mu) x||^2 through %s in that "
                         "form" % (RIDGE_FORM, type(op).__name__))
    if type(block) is SumSquares:
        return 1.0
    if type(block) is _Scaled and type(block.base) is SumSquares:
        return float(block.c)
    raise ValueError("flow_step takes the ridge's block as SumSquares() or SumSquares().scaled(mu), "
                     "as in %s" % RIDGE_FORM)


def flow_step(spec, *, interpret=False, max_tile=1024):
    """Build ``run(data, x, y, xbar, block) -> (x, y, xbar)`` for ``spec``, the
    compiled family's blocks and steps.  Raises ValueError on any other form."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu
    if not interpret:
        from ..transport._pallas_compat import ensure_pallas_device
        ensure_pallas_device(jax.devices()[0])      # the RTX 5090, missing from JAX 0.11.1's table

    kinds = [(type(op), type(blk)) for op, blk in zip(spec.ops[1:], spec.blocks[1:])]
    if (len(spec.ops) != 3 or kinds != [(MultiCommodityFlow, Equality), (CommoditySum, PiecewiseLinearConvex)]
            or type(spec.g_block) is not NonNeg or not spec.zero_cost
            or not (spec.zero_offsets[0] and spec.zero_offsets[2])):
        raise ValueError("flow_step takes minimize pwl(CommoditySum) + a ridge %s "
                         "subject to equality(MultiCommodityFlow), nonneg, with no cost or other offset"
                         % RIDGE_FORM)
    mu = _ridge_scale(spec.ops[0], spec.blocks[0])
    flow = spec.ops[1]
    if flow._forward is None:
        raise ValueError("flow_step needs a sparse incidence")
    slopes, kinks = pwl_envelope(spec.blocks[2])
    E, V, K = flow.E, flow.V, flow.K
    (s0, s1), (e0, e1), (p0, p1) = spec.slices
    tau = jnp.broadcast_to(spec.tau, (spec.n,)).reshape(E, K)
    sigma = jnp.broadcast_to(spec.sigma, (spec.m,))
    sigma_s, sigma_e, sigma_p = sigma[s0:s1].reshape(E, K), sigma[e0:e1].reshape(V, K), sigma[p0:p1]
    fwd, adj = flow._forward, flow._adjoint

    block = int(min(pl.next_power_of_2(K), max_tile))
    tiles = (K + block - 1) // block
    shape = dict(block=block, width=K)
    params = plgpu.CompilerParams(num_warps=4, num_stages=1)
    nodes = pl.pallas_call(functools.partial(_node_kernel, **shape), grid=(V, tiles),
                           out_shape=jax.ShapeDtypeStruct((V, K), jnp.float32),
                           input_output_aliases={6: 0}, interpret=interpret,
                           name="ocs_flow_nodes", compiler_params=params)
    arcs = pl.pallas_call(functools.partial(_arc_kernel, mu=mu, **shape), grid=(E, tiles),
                          out_shape=(jax.ShapeDtypeStruct((E, K), jnp.float32), jax.ShapeDtypeStruct((E, K), jnp.float32),
                                     jax.ShapeDtypeStruct((E, K), jnp.float32), jax.ShapeDtypeStruct((E, tiles), jnp.float32)),
                          input_output_aliases={7: 0, 8: 1, 9: 2}, interpret=interpret,
                          name="ocs_flow_arcs", compiler_params=params)

    def run(data, x, y, xbar, count):
        l_e = data[0][e0:e1].reshape(V, K)
        ys, ye, yp = y[s0:s1].reshape(E, K), y[e0:e1].reshape(V, K), y[p0:p1]

        def iteration(_k, state):
            F, Fbar, ys, ye, yp, total = state
            ye = nodes(fwd.ptr, fwd.idx, fwd.val, sigma_e, l_e, Fbar, ye)
            yp = pwl_conjugate_prox(slopes, kinks, yp + sigma_p * total, sigma_p)
            F, Fbar, ys, totals = arcs(adj.ptr, adj.idx, adj.val, tau, sigma_s, ye, yp, F, Fbar, ys)
            return F, Fbar, ys, ye, yp, totals.sum(axis=1)

        Fbar = xbar.reshape(E, K)
        F, Fbar, ys, ye, yp, _ = lax.fori_loop(
            0, count, iteration, (x.reshape(E, K), Fbar, ys, ye, yp, Fbar.sum(axis=1)))
        return F.reshape(-1), jnp.concatenate([ys.reshape(-1), ye.reshape(-1), yp]), Fbar.reshape(-1)

    return run
