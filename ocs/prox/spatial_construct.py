"""Constructing a spatial-full cone metric from OPERATOR PRODUCTS ALONE, float32.

Implements SPEC.md of ``candidates/product_only_metric_20260930``, sha256
``29401a6ab8c30a8801a3d9f151d8d380a5399157757d2ae05ea934e822dbc489``, frozen
before this file, with the moment estimated from probes (2026-12-08, below).

WHAT THIS CHANGES, AND THE ONE THING IT DOES NOT
------------------------------------------------
The archived construction that produced the measured gain reads its operator
through exactly one object: the cone term's scaled Gram

    G = A T A^T,       A = K restricted to the cone term's rows,

and it consumes ``G`` as ``G[0, 0]`` together with the eigendecomposition of
``G[1:, 1:]``.  Everything after that is a scalar level problem in ``k``
variables and touches no operator at all.  The archive obtains ``G`` by forming
``K.toarray()``, which its own code marks ``REFERENCE ONLY``.

This module ESTIMATES ``G`` from forward products with random sign probes,

    G_hat = (1/p) sum_q w_q w_q^T,      w_q = A (T^{1/2} z_q),  z_q in {+-1}^n,

an unbiased estimate (``E[w w^T] = A T A^T``) at a cost of ``p`` forward
applications, and then runs the archive's selection rule UNCHANGED on that
estimate.  This is the estimator of the 'full' class and of the stochastic
matrix-free equilibration (Diamond and Boyd).  The operator is never applied to
a unit vector, so no entry, row or column of ``K`` is formed, and the exact
``G`` is never formed either.  (Until 2026-12-08 the module formed the exact
``G`` column by column as ``A (T (A^T e_j))``, whose ``A^T e_j`` is a row of
``A``.  Miria's ruling of that day: the opt-in paths are made operator pure by
probe estimation.)  The objective, the box, the condition cap, the constant
``MU`` and the scalar-weight policy are the archive's, ported and not
redesigned.

WHAT THIS IS, NAMED HONESTLY
----------------------------
A stochastic product-only BLOCK-MOMENT constructor.  The estimate's relative
error is of order ``sqrt(k / p)``, so the metric is built from an approximate
moment, and the compiler re-measures the spectral bound from products with the
metric in place.  It holds a ``k`` by ``k`` matrix and runs one symmetric
eigendecomposition on it, so it costs ``O(k^2)`` storage and ``O(k^3)`` work in
the SPATIAL BLOCK SIZE, not in the problem dimension.  It is not a constructor
for a million-dimensional cone and nothing here describes it as one.  A cone
above ``MAX_CONSTRUCT_K`` is REFUSED by name, with its cost.

THE SELECTION RULE, PORTED
--------------------------
With ``phi(x, g) = g e^x / 2 - r x / 2 + MU x^2 / 8``, convex in ``x``:

* ``clipped_roots`` minimizes each ``phi`` over the box ``[LO, HI]``, by
  bisection on ``h(x) = g e^x + MU x / 2 - r``, which is increasing;
* ``level_solve`` takes those roots, and when their spread exceeds the condition
  cap ``LCAP`` it bisects the level ``m`` and clips to ``[m, m + LCAP]``;
* ``solve_cone`` for the spatial class reads ``g = (G00, eig(Gzz))``, solves the
  level problem, and returns ``a = exp(x_0)``, ``b = exp(x_1..)``, ``Q`` the
  spatial eigenvectors.

Every constant is the archive's: ``LO = -4``, ``HI = 4``,
``LCAP = log(100)``, ``MU = 1``.  The probe count is this module's:
``max(SKETCH_MIN_PROBES, SKETCH_PROBES_PER_DIM * k)``.

FLOAT32 IS THE PRODUCTION TARGET
--------------------------------
The products, the accumulated moment estimate, the eigendecomposition, the root
solves and the resulting factors are float32.  This module does not ask float32 to reproduce
a float64 trajectory and does not compare eigenvectors.  What is compared, in the
gate, is the metric's ACTION and the construction's objective value.

``T`` is FIXED while the moment is taken, so what this produces is a CONDITIONAL
ROW-METRIC construction and not a solution of the joint row and column problem.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from .spatial_soc import SpatialFullSOCMetric

__all__ = ["block_moment", "default_probes", "solve_cone_spatial",
           "construct_spatial_full", "ConstructionRefused", "ProductCount",
           "LO", "HI", "LCAP", "MU", "ROOT_STEPS", "LEVEL_STEPS",
           "MAX_CONSTRUCT_K", "SKETCH_PROBES_PER_DIM", "SKETCH_MIN_PROBES"]

#: The archive's log-eigenvalue box for H, its condition cap and its constant.
LO, HI = -4.0, 4.0
LCAP = math.log(100.0)
MU = 1.0

#: Bisection counts, the archive's.  Fixed, so the construction is deterministic.
ROOT_STEPS = 120
LEVEL_STEPS = 200

#: The temporary budget for the moment, in float32 ELEMENTS.  The microbatch is
#: chosen so that the batch of probes is at most this many elements, which
#: bounds the construction's peak temporary at O(n q + k q + k^2) instead of
#: O(n p).  Two million elements is eight megabytes in float32.
MOMENT_TEMPORARY_ELEMENTS = 2 << 20

#: The supported spatial block size.  Above this the moment's O(k^2) storage and
#: O(k^3) eigendecomposition stop being a sensible price for a metric, and the
#: constructor REFUSES rather than substituting something cheaper without saying
#: so.  Raising it is a measurement, not a default.
MAX_CONSTRUCT_K = 1024

#: Sign probes per spatial dimension for the moment estimate, and the floor.
#: The estimate's relative error is of order sqrt(k / p), about 1/4 at the
#: default.  A larger count is a declared, measured choice, not a default.
SKETCH_PROBES_PER_DIM = 16
SKETCH_MIN_PROBES = 64


class ConstructionRefused(Exception):
    """Raised when no metric of the declared class can be constructed."""


class ProductCount:
    """Counts what the constructor asked of the operator, so the cost is a fact.

    A constructor is product-only because the only thing it touched was
    ``matvec`` and ``rmatvec``, and the way to say that credibly is to count
    them and to report the count beside the result.
    """

    __slots__ = ("forward", "adjoint", "metric", "vectorized", "probe",
                 "microbatch", "peak_temporary", "sketch_probes")

    def __init__(self):
        self.forward = 0
        self.adjoint = 0
        self.metric = 0
        self.vectorized = None
        self.probe = 0
        self.microbatch = None
        self.peak_temporary = None
        self.sketch_probes = None

    def record(self):
        return {"forward_applications": int(self.forward),
                "adjoint_applications": int(self.adjoint),
                "primal_metric_applications": int(self.metric),
                "total_operator_applications": int(self.forward + self.adjoint),
                "vectorized": self.vectorized,
                "failed_vectorization_probe": bool(self.probe),
                "microbatch_probes": self.microbatch,
                "sketch_probes": self.sketch_probes,
                "peak_temporary_elements": self.peak_temporary}

    def __repr__(self):                                  # pragma: no cover
        return f"ProductCount({self.record()})"


def default_probes(k):
    """The sketch's default probe count for a block of size ``k``."""
    return int(max(SKETCH_MIN_PROBES, SKETCH_PROBES_PER_DIM * int(k)))


def block_moment(matvec, rmatvec, k, n, tau, *, count=None, dtype=jnp.float32,
                 batch=None, probes=None, seed=0):
    """A probe estimate of ``G = A T A^T``, ``k`` by ``k``, from FORWARD PRODUCTS.

    ``matvec`` maps ``R^n -> R^k`` and is the cone term's forward action.
    ``rmatvec`` (``R^k -> R^n``) is accepted for the common signature and is
    never called.  ``tau`` is the fixed primal scaling, a vector of length ``n``
    or a scalar.

    For a random sign vector ``z`` in ``R^n`` put ``w = A (T^{1/2} z)``.  Then
    ``E[w w^T] = A T^{1/2} E[z z^T] T^{1/2} A^T = A T A^T``, so the pooled
    sample matrix of the probe images

        G_hat = (1 / p) sum_q w_q w_q^T

    is an unbiased estimate of ``G``.  This is the estimator the 'full' class of
    ``ocs.solver.metric_construct`` uses, the stochastic matrix-free idea of
    Diamond and Boyd.  The cost is ``p`` forward applications and no adjoint.
    The operator is never applied to a unit vector, so no row, column or entry
    of ``A`` is formed, and ``G`` itself is never formed either: only its
    estimate.  The relative error of ``G_hat`` is of order ``sqrt(k / p)``.

    Probe ``q`` is drawn from ``fold_in(PRNGKey(seed), q)``, so the estimate
    does not depend on how the probes are batched.  The estimate is symmetric
    by construction and is symmetrized EXPLICITLY at the end, because its
    float32 accumulation need not be bitwise symmetric and a silent asymmetry
    would be inherited by the eigendecomposition.
    """
    del rmatvec                                   # forward products only
    k = int(k)
    if k > MAX_CONSTRUCT_K:
        raise ConstructionRefused(
            f"spatial-full construction: the cone's block size is {k}, above the "
            f"supported {MAX_CONSTRUCT_K}. The block moment costs O(k^2) storage "
            f"and its eigendecomposition O(k^3), so this is refused rather than "
            f"replaced by a cheaper estimate without saying so.")
    p = default_probes(k) if probes is None else int(probes)
    if p < 1:
        raise ValueError("the moment sketch needs at least one probe")
    root_tau = jnp.sqrt(jnp.asarray(tau, dtype))
    key = jax.random.PRNGKey(int(seed))
    # MICROBATCH.  A batch of q probes holds a (q, n) probe array and a (q, k)
    # array of images, so the batch is chosen to bound the temporary at
    # O(n q + k q + k^2) rather than O(n p).
    if batch is None:
        batch = int(min(p, max(1, MOMENT_TEMPORARY_ELEMENTS // max(1, int(n)))))
    else:
        batch = max(1, int(batch))

    def probe(q):
        z = jax.random.rademacher(jax.random.fold_in(key, q), (int(n),), dtype=dtype)
        return z * root_tau

    def image(q):
        return jnp.reshape(jnp.asarray(matvec(probe(q)), dtype), (k,))

    # vmap over the probes, which is the SAME p forward applications: a
    # vectorized map of matvec is matvec applied to each probe, not a different
    # operation.  A caller's matvec need not be traceable, though.  One that
    # converts to numpy internally cannot be vmapped, and refusing such an
    # operator would be refusing a legitimate one, so the loop is kept as a
    # FALLBACK and the record says which path ran.
    G = jnp.zeros((k, k), dtype)
    mapped = True
    try:
        for start in range(0, p, batch):
            stop = min(p, start + batch)
            W = jax.vmap(image)(jnp.arange(start, stop))          # (q, k)
            G = G + jnp.matmul(W.T, W, precision=jax.lax.Precision.HIGHEST)
    except Exception:
        # The attempt enters the callable once before it fails, so the
        # fallback costs AT MOST one extra forward application.  The flag
        # records that the attempt was made and paid for.
        G, mapped = jnp.zeros((k, k), dtype), False
        for q in range(p):
            w = image(q)
            G = G + jnp.outer(w, w)
    if count is not None:
        count.adjoint += 0
        count.metric += p
        count.forward += p
        count.sketch_probes = p
        count.vectorized = mapped
        count.probe = 0 if mapped else 1
        count.microbatch = batch if mapped else 1
        # the probe batch, its images and the retained moment, in elements
        q = batch if mapped else 1
        count.peak_temporary = int(n) * q + k * q + k * k
    G = G / jnp.asarray(p, dtype)
    return 0.5 * (G + G.T)


def _phi(x, g, r):
    """The archive's per-coordinate energy, ``g e^x / 2 - r x / 2 + MU x^2 / 8``."""
    return 0.5 * g * jnp.exp(x) - 0.5 * r * x + MU * x * x / 8.0


def _clipped_roots(g, r):
    """``argmin`` of ``phi`` over ``[LO, HI]``, by bisection on an increasing h.

    ``h(x) = g e^x + MU x / 2 - r`` is ``2 phi'(x)`` and is increasing, so a
    fixed count of bisections is exact enough and is deterministic, which is what
    the rest of this project asks of a root solve.
    """
    dtype = g.dtype

    def h(x):
        return g * jnp.exp(x) + 0.5 * MU * x - r

    def body(_i, bounds):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        positive = h(mid) > 0
        return (jnp.where(positive, lo, mid), jnp.where(positive, mid, hi))

    lo = jnp.full(g.shape, jnp.asarray(LO, dtype))
    hi = jnp.full(g.shape, jnp.asarray(HI, dtype))
    lo, hi = jax.lax.fori_loop(0, ROOT_STEPS, body, (lo, hi))
    x = 0.5 * (lo + hi)
    x = jnp.where(h(jnp.full(g.shape, jnp.asarray(LO, dtype))) >= 0, LO, x)
    x = jnp.where(h(jnp.full(g.shape, jnp.asarray(HI, dtype))) <= 0, HI, x)
    return x


def _level_solve(g, weights, r):
    """The archive's level problem, with the condition cap enforced by clipping.

    ``min sum_i w_i phi_{g_i}(x_i)`` over the box, subject to
    ``max x - min x <= LCAP``.  Unconstrained the answer is the per-coordinate
    roots.  When their spread exceeds the cap the optimal level is found by
    bisecting the derivative of the partial minimum, exactly as the archive does.
    """
    dtype = g.dtype
    roots = _clipped_roots(g, r)
    spread = jnp.max(roots) - jnp.min(roots)

    def dphi(x, gg):
        return 0.5 * gg * jnp.exp(x) - 0.5 * r + MU * x / 4.0

    def dF(m):
        low = roots < m
        high = roots > m + LCAP
        return (jnp.sum(jnp.where(low, weights * dphi(m, g), 0.0))
                + jnp.sum(jnp.where(high, weights * dphi(m + LCAP, g), 0.0)))

    def body(_i, bounds):
        a, b = bounds
        mid = 0.5 * (a + b)
        return jax.lax.cond(dF(mid) > 0, lambda: (a, mid), lambda: (mid, b))

    a0 = jnp.min(roots)
    b0 = jnp.max(roots) - jnp.asarray(LCAP, dtype)
    a, b = jax.lax.fori_loop(0, LEVEL_STEPS, body, (a0, b0))
    level = 0.5 * (a + b)
    capped = jnp.clip(roots, level, level + LCAP)
    x = jnp.where(spread <= LCAP, roots, capped)
    return x, jnp.sum(weights * _phi(x, g, r))


def solve_cone_spatial(G, r):
    """The archive's spatial-class selection rule, on a block moment.

    Returns ``(a, b, Q, energy, g)``.  ``g`` is the vector of energies the level
    problem was solved on, ``(G00, eig(Gzz))`` floored at zero, which is the
    archive's own guard against a moment that float arithmetic made slightly
    indefinite.  The floor is EXPLICIT and the number of coordinates it moved is
    reported by the caller, because clipping a materially indefinite moment
    silently is how a construction stops describing its problem.
    """
    G = jnp.asarray(G)
    k = G.shape[0]
    spatial = 0.5 * (G[1:, 1:] + G[1:, 1:].T)
    evz, Vz = jnp.linalg.eigh(spatial)
    raw = jnp.concatenate([G[0:1, 0], evz])
    g = jnp.maximum(raw, 0.0)
    x, energy = _level_solve(g, jnp.ones((k,), G.dtype), jnp.asarray(r, G.dtype))
    return jnp.exp(x[0]), jnp.exp(x[1:]), Vz, energy, g, raw


def construct_spatial_full(matvec, rmatvec, k, n, tau, r, *, layout=None,
                           dtype=jnp.float32, batch=None, count=None,
                           payoff_comparator=None, payoff_threshold=None,
                           probes=None, seed=0):
    """``(a, b, Q)`` for one second-order cone, from products alone.

    ``r`` is the archive's shape scalar ``sqrt(n / m)``, which is read from the
    problem's DIMENSIONS and not from the operator.  The moment is the probe
    estimate of :func:`block_moment` (``probes`` sign probes, default
    :func:`default_probes`, drawn from ``seed``).

    Returns ``(metric, record)``.  ``record`` carries the product counts, the
    construction energy, the floor's activity and the resulting condition number,
    so the cost and the domain of the construction are facts beside the metric
    rather than claims about it.
    """
    count = ProductCount() if count is None else count
    G = block_moment(matvec, rmatvec, k, n, tau, count=count, dtype=dtype,
                     batch=batch, probes=probes, seed=seed)
    if not bool(jnp.all(jnp.isfinite(G))):
        raise ConstructionRefused(
            "spatial-full construction: the block moment is not finite, so the "
            "operator's products are not usable here. Nothing is repaired.")
    a, b, Q, energy, g, raw = solve_cone_spatial(G, r)
    floored = int(jnp.sum(raw < 0))
    worst = float(jnp.min(raw))
    metric = SpatialFullSOCMetric(a, b, Q, layout=layout)
    record = {
        "products": count.record(),
        "block_size_k": int(k),
        "construction_energy": float(energy),
        "moment_floor_active": floored,
        "moment_min_eigenvalue": worst,
        "metric_condition": float(jnp.max(jnp.concatenate([a[None], b]))
                                  / jnp.max(jnp.asarray(
                                      [float(jnp.min(jnp.concatenate([a[None], b]))),
                                       1e-30]))),
        "conditional": ("T was held FIXED while the moment was taken, so this is "
                        "a conditional ROW-metric construction and not a solution "
                        "of the joint row and column problem"),
        "moment": (f"probe estimate (1/p) sum w w^T, w = A T^(1/2) z, from p = "
                   f"{count.sketch_probes} sign probes (seed {int(seed)}), forward "
                   "products only; relative error of order sqrt(k/p)"),
        "sketch_probes": count.sketch_probes,
        "dtype": str(jnp.asarray(G).dtype),
    }
    if payoff_comparator is not None:
        # What the constructed metric adds over the block's native class, read off the
        # probe estimate of the block moment formed here (ocs.solver.metric_payoff).
        from ..solver import metric_payoff as _payoff
        # dense() stacks one matrix per cone; this construction builds one shared shape.
        shape = np.asarray(metric.dense(), np.float64)
        shape = shape[0] if shape.ndim == 3 else shape
        record["payoff"] = _payoff.payoff_entry(np.asarray(G, np.float64), shape,
                                                payoff_comparator, payoff_threshold)
    return metric, record
