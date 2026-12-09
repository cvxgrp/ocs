"""Alternating (RAS) matrix-free equilibration from operator products only.

Classical RAS/Sinkhorn alternation balances the squared row and column norms
of the scaled operator D K E by updating the row logs and then the column
logs, each in closed form from the current other side.  It needs the squared
row sums D^2 |K|^{o2} E^2 1 and the squared column sums E^2 |K^T|^{o2} D^2 1.
Here they are never read from the operator's entries.  For a random sign
vector z,

    E[(D K E z)_i^2] = sum_j D_ii^2 K_ij^2 E_jj^2,

so the mean of (D K E z)^2 over sign probes estimates the squared row sums
from forward products, and the mean of (E K^T D w)^2 over sign probes w
estimates the squared column sums from adjoint products.  This is the
estimator of the stochastic equilibration (SMFE, Diamond and Boyd), used
inside the RAS alternation instead of a stochastic gradient step.

Each half-step draws fresh probes.  The returned scalings are the averages
of the log iterates over the second half of the iterations, which averages
the probe noise of those iterates.  Coupled (scalar-class) row blocks share
one log scale at every iterate, as before.  A final power iteration on the
scaled operator applies the PDHG safety rescale, shared with SMFE.

The operator is reached only through ``matvec`` and ``rmatvec``: nothing it
declares about itself and none of its arrays are read.  Oracle budget:
``2 * iters * probes`` products for the alternation plus 30 for the norm.

This does not extend the diagonal class (the van der Sluis ceiling stands).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .equilibrate import _power_norm


def exact_equilibration(matvec, rmatvec, n, m, scalar_spans=(), *, iters=40,
                        probes=16, safety=0.9, seed=0, M_clip=6.0):
    """RAS equilibration in log space, squared sums estimated from products.

    Returns (tau, sigma, scaled_norm) like ``smfe_equilibration``:
    tau = e^{2v} (primal, per column), sigma = e^{2u} (dual, per row),
    both multiplied by the shared spectral safety rescale.
    """
    spans = tuple((int(a), int(b)) for a, b in scalar_spans)
    iters = int(iters)
    probes = int(probes)
    if iters < 2 or probes < 1:
        raise ValueError("exact equilibration needs iters >= 2 and probes >= 1")
    first_avg = iters // 2
    r_tgt = jnp.sqrt(jnp.float32(n) / jnp.float32(m))
    s_tgt = jnp.sqrt(jnp.float32(m) / jnp.float32(n))

    def rade(k, d):
        return jnp.where(jax.random.bernoulli(k, 0.5, (d,)), 1.0, -1.0).astype(jnp.float32)

    def row_sums(key, eu, ev):
        # mean over probes of (D K E z)^2, an unbiased estimate of D^2 |K|^2 E^2 1
        def one(_q, carry):
            key, acc = carry
            key, k = jax.random.split(key)
            return key, acc + (eu * matvec(ev * rade(k, n))) ** 2
        key, acc = jax.lax.fori_loop(0, probes, one, (key, jnp.zeros(m, jnp.float32)))
        return key, acc / probes

    def col_sums(key, eu, ev):
        # mean over probes of (E K^T D w)^2, an unbiased estimate of E^2 |K^T|^2 D^2 1
        def one(_q, carry):
            key, acc = carry
            key, k = jax.random.split(key)
            return key, acc + (ev * rmatvec(eu * rade(k, m))) ** 2
        key, acc = jax.lax.fori_loop(0, probes, one, (key, jnp.zeros(n, jnp.float32)))
        return key, acc / probes

    def body(t, carry):
        key, u, v, usum, vsum = carry
        key, row = row_sums(key, jnp.exp(u), jnp.exp(v))
        w_u = u + 0.5 * (jnp.log(r_tgt) - jnp.log(row + 1e-30))   # unclipped
        u = jnp.clip(w_u, -M_clip, M_clip)
        for (a, b) in spans:                      # scalar-class blocks share one scale
            # mean of the unclipped tentative point, then clip the scalar
            u = u.at[a:b].set(jnp.clip(jnp.mean(w_u[a:b]), -M_clip, M_clip))
        key, col = col_sums(key, jnp.exp(u), jnp.exp(v))
        v = jnp.clip(v + 0.5 * (jnp.log(s_tgt) - jnp.log(col + 1e-30)), -M_clip, M_clip)
        keep = (t >= first_avg).astype(jnp.float32)
        return (key, u, v, usum + keep * u, vsum + keep * v)

    @jax.jit
    def run():
        key = jax.random.PRNGKey(seed)
        u0 = jnp.zeros(m, jnp.float32)
        v0 = jnp.zeros(n, jnp.float32)
        _key, _u, _v, usum, vsum = jax.lax.fori_loop(
            0, iters, body, (key, u0, v0, jnp.zeros(m, jnp.float32), jnp.zeros(n, jnp.float32)))
        count = jnp.float32(iters - first_avg)
        u, v = usum / count, vsum / count
        tau = jnp.exp(2.0 * v)
        sigma = jnp.exp(2.0 * u)
        st, sg = jnp.sqrt(tau), jnp.sqrt(sigma)
        nrm = _power_norm(lambda x: sg * matvec(st * x),
                          lambda y: st * rmatvec(sg * y), n, iters=15, seed=seed + 7)
        scale = safety / (nrm + 1e-30)
        return tau * scale, sigma * scale, nrm

    tau, sigma, nrm = run()
    return tau, sigma, float(nrm)
