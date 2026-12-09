"""The product-only spatial-full constructor (product_only_metric_20260930).

Gate for `SPEC.md`, sha256
29401a6ab8c30a8801a3d9f151d8d380a5399157757d2ae05ea934e822dbc489, frozen before
any of it was written, with the moment estimated from probes since 2026-12-08.

THE CLAIM UNDER TEST. The archived construction reads its operator through
exactly one object, the cone's scaled Gram `G = A T A^T`, consumed as `G[0,0]`
and `eigh(G[1:,1:])`. The archive forms it from `K.toarray()`, which its own code
marks REFERENCE ONLY. This module ESTIMATES `G` as the pooled sample matrix of
`p` sign-probe images `w = A T^(1/2) z`, from `p` forward applications and no
adjoint, and runs the archive's selection rule unchanged on that estimate. The
operator is never applied to a unit vector, so no row, column or entry of `A` is
formed (Miria, 2026-12-08: the opt-in paths are made operator pure by probe
estimation).

HOW "PRODUCT ONLY" IS ESTABLISHED HERE. Not by reading the source and asserting
it. The constructor is run against an operator object that exposes ONLY `matvec`
and `rmatvec`, counts both, and RAISES on every attribute an entry reader would
reach. A constructor that quietly retrieves a dense norm from metadata at its
last step fails this and passes a source inspection. The forward images are
also checked to be images of sign vectors, never of unit vectors.

FLOAT32 IS THE PRODUCTION TARGET. What is compared against the archive is the
metric's ACTION and the construction's energy, on the moment the construction
used. Eigenvector signs, eigenvalue order inside a repeated eigenspace and
entrywise float64 agreement are NOT compared, because none of them is what the
metric does.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ocs.prox import spatial_construct as sc
from ocs.prox import spatial_soc as ss

F32 = np.float32


class EntryAccessBlocked(AssertionError):
    """Raised when anything reaches for the operator's entries."""


class ProductOnlyOperator:
    """An operator that is ONLY a pair of callables, and says so loudly.

    Every attribute an entry reader would reach raises. That includes the ones a
    numpy or scipy object would answer: `A`, `toarray`, `todense`, `data`,
    `indices`, `indptr`, `shape` beyond the declared one, `__array__`,
    `__getitem__`. If the constructor works through this object, it worked
    through products.
    """

    _ALLOWED = {"matvec", "rmatvec", "k", "n", "forward", "adjoint", "_A",
                "_count_forward", "_count_adjoint"}

    def __init__(self, A):
        object.__setattr__(self, "_A", np.asarray(A, np.float64))
        object.__setattr__(self, "k", int(A.shape[0]))
        object.__setattr__(self, "n", int(A.shape[1]))
        object.__setattr__(self, "_count_forward", 0)
        object.__setattr__(self, "_count_adjoint", 0)

    def matvec(self, x):
        object.__setattr__(self, "_count_forward", self._count_forward + 1)
        return jnp.matmul(jnp.asarray(self._A, jnp.float32), jnp.asarray(x, jnp.float32), precision=jax.lax.Precision.HIGHEST)

    def rmatvec(self, y):
        object.__setattr__(self, "_count_adjoint", self._count_adjoint + 1)
        return jnp.matmul(jnp.asarray(self._A, jnp.float32).T, jnp.asarray(y, jnp.float32), precision=jax.lax.Precision.HIGHEST)

    def __getattr__(self, name):
        raise EntryAccessBlocked(
            f"the constructor reached for {name!r} on the operator. Only matvec "
            "and rmatvec are available, which is the whole point of this test.")

    def __array__(self, *a, **k):
        raise EntryAccessBlocked("the constructor tried to array-convert the operator")

    def __getitem__(self, item):
        raise EntryAccessBlocked(f"the constructor tried to index the operator at {item!r}")


def instance(rng, n, k):
    """One cone's operator block and a fixed primal scaling."""
    A = rng.standard_normal((k, n)).astype(F32)
    tau = np.exp(rng.uniform(-0.5, 0.5, n)).astype(F32)
    return A, tau


def dense_moment(A, tau):
    """`A T A^T` formed with entries, the REFERENCE side only."""
    A64 = np.asarray(A, np.float64)
    return (A64 * np.asarray(tau, np.float64)[None, :]) @ A64.T


class RecordingOperator(ProductOnlyOperator):
    """Records every vector the forward product was applied to (outside tracing)."""

    _ALLOWED = ProductOnlyOperator._ALLOWED | {"seen"}

    def __init__(self, A):
        super().__init__(A)
        object.__setattr__(self, "seen", [])

    def matvec(self, x):
        object.__setattr__(self, "_count_forward", self._count_forward + 1)
        self.seen.append(np.asarray(x, np.float64))
        return np.asarray(self._A, np.float32) @ np.asarray(x, np.float32)


def predicted_error(G):
    """The sketch's per-probe RMS relative Frobenius error, an upper bound.

    For sign probes E||w w^T - G||_F^2 <= tr(G)^2 + ||G||_F^2, so the RMS
    relative error of the mean of p images is at most this value / sqrt(p).
    """
    G = np.asarray(G, np.float64)
    t = float(np.trace(G) / np.linalg.norm(G))
    return math.sqrt(t * t + 1.0)


# ---------------------------------------------------------------------------
# the moment itself
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [3, 8, 33])
def test_the_block_moment_is_a_probe_estimate_of_the_gram_from_p_forward_applications(k):
    rng = np.random.default_rng(100 + k)
    n = 4 * k
    A, tau = instance(rng, n, k)
    op = ProductOnlyOperator(A)
    count = sc.ProductCount()
    G = sc.block_moment(op.matvec, op.rmatvec, k, n, jnp.asarray(tau), count=count)
    p = sc.default_probes(k)
    reference = dense_moment(A, tau)
    rel = float(np.linalg.norm(np.asarray(G, np.float64) - reference)
                / np.linalg.norm(reference))
    bound = 3.0 * predicted_error(reference) / math.sqrt(p)
    print(f"k={k}: probe estimate against the dense Gram, {rel:.3e} relative "
          f"(bound {bound:.3e}, p={p}), {count.record()}")
    assert rel <= bound, "the probe estimate is farther from the Gram than its noise allows"
    assert count.forward == p and count.adjoint == 0, count.record()
    assert count.record()["sketch_probes"] == p
    # The operator's OWN counter counts Python calls, and the vectorized path
    # traces the function once per batch of probes. The mathematical count is
    # p either way, which is what ProductCount records.
    assert op._count_adjoint == 0, "the estimate must not call the adjoint"
    if count.record()["vectorized"]:
        assert op._count_forward == -(-p // count.record()["microbatch_probes"])
    else:
        assert op._count_forward == p
    assert np.allclose(np.asarray(G), np.asarray(G).T, rtol=0, atol=0), \
        "the moment must be symmetrized exactly, not nearly"


def test_the_estimate_is_unbiased_and_its_error_falls_with_the_probe_count():
    """Sixteen times the probes cuts the error about four times (sqrt(k/p))."""
    rng = np.random.default_rng(17)
    n, k = 48, 12
    A, tau = instance(rng, n, k)
    op = ProductOnlyOperator(A)
    reference = dense_moment(A, tau)
    errors = {}
    for p in (64, 1024):
        G = sc.block_moment(op.matvec, op.rmatvec, k, n, jnp.asarray(tau), probes=p, seed=3)
        errors[p] = float(np.linalg.norm(np.asarray(G, np.float64) - reference)
                          / np.linalg.norm(reference))
    # unbiased: the mean of independent estimates approaches G
    mean = np.mean([np.asarray(sc.block_moment(op.matvec, op.rmatvec, k, n, jnp.asarray(tau),
                                               probes=64, seed=s), np.float64)
                    for s in range(16)], axis=0)
    mean_err = float(np.linalg.norm(mean - reference) / np.linalg.norm(reference))
    print(f"errors {errors}, mean of 16 seeds at p=64 {mean_err:.3e}")
    assert errors[1024] < errors[64] / 2.0, errors
    assert mean_err < errors[64] / 2.0, (mean_err, errors[64])


def test_the_forward_product_is_applied_to_sign_probes_never_to_unit_vectors():
    """No row, column or entry is formed: every input is T^(1/2) times a sign vector."""
    rng = np.random.default_rng(19)
    n, k = 30, 6
    A, tau = instance(rng, n, k)
    op = RecordingOperator(A)                       # numpy, so the loop path runs
    count = sc.ProductCount()
    sc.block_moment(op.matvec, op.rmatvec, k, n, jnp.asarray(tau), count=count, probes=40)
    assert count.record()["vectorized"] is False
    root = np.sqrt(np.asarray(tau, np.float64))
    real = [x for x in op.seen if x.shape == (n,)]
    assert len(real) >= 40
    for x in real:
        z = x / root
        assert np.allclose(np.abs(z), 1.0, rtol=1e-6), "an input was not a scaled sign vector"
        assert np.count_nonzero(x) == n, "an input was a sparse (unit-like) vector"


def test_the_moment_never_touches_an_entry():
    """The wrapper raises on everything an entry reader would reach."""
    rng = np.random.default_rng(7)
    A, tau = instance(rng, 40, 10)
    op = ProductOnlyOperator(A)
    for name in ("toarray", "todense", "data", "indices", "indptr", "T", "A"):
        with pytest.raises(EntryAccessBlocked):
            getattr(op, name)
    with pytest.raises(EntryAccessBlocked):
        np.asarray(op)
    with pytest.raises(EntryAccessBlocked):
        op[0, 0]
    # and the constructor runs through it without tripping any of them
    sc.block_moment(op.matvec, op.rmatvec, 10, 40, jnp.asarray(tau))


def test_a_cone_above_the_supported_block_size_is_refused_with_its_cost():
    rng = np.random.default_rng(11)
    A, tau = instance(rng, 8, 4)
    op = ProductOnlyOperator(A)
    with pytest.raises(sc.ConstructionRefused, match="above the supported"):
        sc.block_moment(op.matvec, op.rmatvec, sc.MAX_CONSTRUCT_K + 1, 8,
                        jnp.asarray(tau))


class NumpyOnlyOperator(ProductOnlyOperator):
    """A legitimate operator whose callable is NOT traceable.

    A caller's ``matvec`` may convert to numpy internally, which cannot be
    vmapped. Refusing such an operator would be refusing a legitimate one, so the
    constructor falls back to the probe loop and says so.
    """

    def matvec(self, x):
        object.__setattr__(self, "_count_forward", self._count_forward + 1)
        return np.asarray(self._A, np.float32) @ np.asarray(x, np.float32)

    def rmatvec(self, y):
        object.__setattr__(self, "_count_adjoint", self._count_adjoint + 1)
        return np.asarray(self._A, np.float32).T @ np.asarray(y, np.float32)


def test_an_untraceable_operator_falls_back_and_says_so():
    rng = np.random.default_rng(77)
    n, k = 40, 10
    A, tau = instance(rng, n, k)
    fast = ProductOnlyOperator(A)
    slow = NumpyOnlyOperator(A)
    c_fast, c_slow = sc.ProductCount(), sc.ProductCount()
    G_fast = sc.block_moment(fast.matvec, fast.rmatvec, k, n, jnp.asarray(tau),
                             count=c_fast)
    G_slow = sc.block_moment(slow.matvec, slow.rmatvec, k, n, jnp.asarray(tau),
                             count=c_slow)
    p = sc.default_probes(k)
    assert c_fast.record()["vectorized"] is True
    assert c_slow.record()["vectorized"] is False
    assert c_slow.forward == p and c_slow.adjoint == 0
    # The attempt is paid for: the untraceable callable is entered once on the
    # forward before the vectorized map fails, and the adjoint is never entered.
    assert c_slow.record()["failed_vectorization_probe"] is True
    assert slow._count_forward == p + 1, slow._count_forward
    assert slow._count_adjoint == 0, slow._count_adjoint
    rel = float(np.linalg.norm(np.asarray(G_fast) - np.asarray(G_slow))
                / max(1e-30, np.linalg.norm(np.asarray(G_fast))))
    print(f"vectorized against the fallback: {rel:.3e} relative")
    assert rel <= 1e-5, "the two paths must compute the same estimate from the same probes"


def test_the_temporary_is_bounded_by_the_budget():
    """The storage claim, not just the access claim.

    A batch of q probes holds a (q, n) probe array and a (q, k) array of images.
    Mapping all p probes at once would hold p n elements, more than the k n of
    the operator itself. The microbatch has to bound the temporary at
    `O(n q + k q + k^2)`.
    """
    rng = np.random.default_rng(303)
    # n large relative to k, and a STRUCTURED operator so that regime costs
    # nothing to test: a selection of k coordinates followed by a small dense
    # mix. Its own storage is O(k^2 + k) whatever n is.
    n, k = 200000, 64
    sel = np.sort(rng.choice(n, size=k, replace=False))
    mix = rng.standard_normal((k, k)).astype(F32)
    tau = np.exp(rng.uniform(-0.5, 0.5, n)).astype(F32)

    class Structured(ProductOnlyOperator):
        def __init__(self):
            object.__setattr__(self, "k", k)
            object.__setattr__(self, "n", n)
            object.__setattr__(self, "_count_forward", 0)
            object.__setattr__(self, "_count_adjoint", 0)

        def matvec(self, x):
            object.__setattr__(self, "_count_forward", self._count_forward + 1)
            return jnp.matmul(jnp.asarray(mix), jnp.asarray(x)[jnp.asarray(sel)], precision=jax.lax.Precision.HIGHEST)

        def rmatvec(self, y):
            object.__setattr__(self, "_count_adjoint", self._count_adjoint + 1)
            small = jnp.matmul(jnp.asarray(mix).T, jnp.asarray(y), precision=jax.lax.Precision.HIGHEST)
            return jnp.zeros((n,), jnp.float32).at[jnp.asarray(sel)].set(small)

    op = Structured()
    count = sc.ProductCount()
    sc.block_moment(op.matvec, op.rmatvec, k, n, jnp.asarray(tau), count=count)
    rec = count.record()
    p = sc.default_probes(k)
    print(f"n={n} k={k} p={p}: microbatch {rec['microbatch_probes']}, peak temporary "
          f"{rec['peak_temporary_elements']} elements against {p * n} for every probe at once")
    assert rec["microbatch_probes"] < p, "the default mapped every probe at once"
    q = rec["microbatch_probes"]
    assert rec["peak_temporary_elements"] <= sc.MOMENT_TEMPORARY_ELEMENTS + k * q + k * k
    assert rec["peak_temporary_elements"] < n * k, \
        "the temporary is no smaller than the operator's transpose"
    # and the applications are still exactly p, the microbatch is not a cost
    assert count.forward == p and count.adjoint == 0


def test_a_small_operator_may_map_every_probe_at_once():
    """When `n p` is inside the budget there is nothing to bound, and `q = p`."""
    rng = np.random.default_rng(304)
    n, k = 40, 12
    A, tau = instance(rng, n, k)
    op = ProductOnlyOperator(A)
    count = sc.ProductCount()
    sc.block_moment(op.matvec, op.rmatvec, k, n, jnp.asarray(tau), count=count)
    p = sc.default_probes(k)
    assert count.record()["microbatch_probes"] == p
    assert n * p <= sc.MOMENT_TEMPORARY_ELEMENTS


def test_batching_does_not_change_the_moment():
    """The probes may be taken in batches, and the answer may not depend on it."""
    rng = np.random.default_rng(13)
    n, k = 60, 12
    A, tau = instance(rng, n, k)
    op = ProductOnlyOperator(A)
    full = np.asarray(sc.block_moment(op.matvec, op.rmatvec, k, n,
                                      jnp.asarray(tau)))
    for batch in (1, 3, 5, 64):
        got = np.asarray(sc.block_moment(op.matvec, op.rmatvec, k, n,
                                         jnp.asarray(tau), batch=batch))
        # To ROUNDOFF, not bitwise: probe q is drawn from fold_in(key, q) on
        # every path, and the backend associates the batched sums differently.
        rel = float(np.linalg.norm(got - full) / max(1e-30, np.linalg.norm(full)))
        assert rel <= 1e-5, f"batch {batch} changed the moment by {rel:.3e}"


# ---------------------------------------------------------------------------
# the selection rule, ported unchanged
# ---------------------------------------------------------------------------
def reference_solve_cone(G, r):
    """The archive's rule, re-implemented in float64 from its published source.

    `metrics.solve_cone(G, "spatial", r)` with `analyze.level_solve` and
    `analyze.clipped_roots`, at the archive's constants. Written here from the
    mathematics so the test does not import the code under test.
    """
    G = np.asarray(G, np.float64)
    k = G.shape[0]
    evz, Vz = np.linalg.eigh(0.5 * (G[1:, 1:] + G[1:, 1:].T))
    g = np.maximum(np.concatenate([[G[0, 0]], evz]), 0.0)

    def phi(x, gg):
        return 0.5 * gg * np.exp(x) - 0.5 * r * x + sc.MU * x * x / 8.0

    def h(x, gg):
        return gg * np.exp(x) + 0.5 * sc.MU * x - r

    lo = np.full(g.shape, sc.LO)
    hi = np.full(g.shape, sc.HI)
    for _ in range(sc.ROOT_STEPS):
        mid = 0.5 * (lo + hi)
        pos = h(mid, g) > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    roots = 0.5 * (lo + hi)
    roots = np.where(h(np.full(g.shape, sc.LO), g) >= 0, sc.LO, roots)
    roots = np.where(h(np.full(g.shape, sc.HI), g) <= 0, sc.HI, roots)

    if roots.max() - roots.min() <= sc.LCAP:
        x = roots
    else:
        def dphi(xx, gg):
            return 0.5 * gg * np.exp(xx) - 0.5 * r + sc.MU * xx / 4.0

        def dF(m):
            low = roots < m
            high = roots > m + sc.LCAP
            return (np.sum(dphi(m, g[low])) + np.sum(dphi(m + sc.LCAP, g[high])))

        a, b = roots.min(), roots.max() - sc.LCAP
        for _ in range(sc.LEVEL_STEPS):
            mid = 0.5 * (a + b)
            if dF(mid) > 0:
                b = mid
            else:
                a = mid
        level = 0.5 * (a + b)
        x = np.clip(roots, level, level + sc.LCAP)
    return np.exp(x[0]), np.exp(x[1:]), Vz, float(np.sum(phi(x, g)))


def metric_action(a, b, Q, v):
    """`M v` in the original coordinates, host float64."""
    a = float(a)
    b = np.asarray(b, np.float64)
    Q = np.asarray(Q, np.float64)
    v = np.asarray(v, np.float64)
    return np.concatenate([[a * v[0]], Q @ (b * (Q.T @ v[1:]))])


def compare_to_archive(metric, energy, G, r, rng):
    """Worst relative action difference and the energy difference, against the
    archive's rule run in float64 on the moment ``G``."""
    ra, rb, rQ, renergy = reference_solve_cone(G, r)
    k = np.asarray(G).shape[0]
    worst = 0.0
    for _ in range(30):
        v = rng.standard_normal(k)
        mine = metric_action(metric.a, metric.b, metric.Q, v)
        theirs = metric_action(ra, rb, rQ, v)
        worst = max(worst, float(np.linalg.norm(mine - theirs)
                                 / max(1e-30, np.linalg.norm(theirs))))
    energy_rel = abs(energy - renergy) / max(1e-30, abs(renergy))
    return worst, energy_rel


@pytest.mark.parametrize("k", [3, 9, 33, 65])
def test_the_selection_rule_matches_the_archives_on_the_metric_action(k):
    """Compared by ACTION and ENERGY, never by eigenvectors.

    The metric is `diag(a, Q diag(b) Q^T)`. Two eigendecompositions of the same
    spatial block may differ in sign and, inside a repeated eigenspace, in basis,
    while defining the SAME metric. So the comparison is what the metric does.
    The rule is checked on the exact Gram (the archive's own input, supplied
    here as data) and, for the construction, on the probe estimate it used.
    """
    rng = np.random.default_rng(200 + k)
    n = 3 * k
    A, tau = instance(rng, n, k)
    r = float(math.sqrt(n / (n + k)))
    # 1. The ported rule on a supplied moment is the archive's rule.
    G = dense_moment(A, tau)
    a, b, Q, energy, _g, _raw = sc.solve_cone_spatial(jnp.asarray(G, jnp.float32),
                                                     jnp.float32(r))
    worst, energy_rel = compare_to_archive(ss.SpatialFullSOCMetric(a, b, Q, layout=("soc",)),
                                           float(energy), G, r, rng)
    print(f"k={k}: rule on the Gram, action {worst:.3e}, energy {energy_rel:.3e}")
    assert worst <= 5e-4, f"the ported rule ACTS differently: {worst:.3e}"
    assert energy_rel <= 5e-5, f"the ported rule's energy differs: {energy_rel:.3e}"
    # 2. The construction is that rule applied to its own probe estimate.
    op = ProductOnlyOperator(A)
    metric, record = sc.construct_spatial_full(op.matvec, op.rmatvec, k, n,
                                               jnp.asarray(tau), r,
                                               layout=("soc",))
    G_hat = np.asarray(sc.block_moment(op.matvec, op.rmatvec, k, n, jnp.asarray(tau)),
                       np.float64)
    worst, energy_rel = compare_to_archive(metric, record["construction_energy"], G_hat, r, rng)
    print(f"k={k}: construction against the rule on its estimate, action {worst:.3e}, "
          f"energy {energy_rel:.3e}, {record['products']['total_operator_applications']} "
          f"applications")
    assert worst <= 5e-4, f"the constructed metric ACTS differently: {worst:.3e}"
    assert energy_rel <= 5e-5, f"the construction energy differs: {energy_rel:.3e}"
    assert record["sketch_probes"] == sc.default_probes(k)


def test_the_condition_cap_is_enforced_exactly_as_the_archive_does():
    """A moment with a wide spectrum must come back inside the cap."""
    rng = np.random.default_rng(31)
    k, n = 12, 48
    # a deliberately ill-conditioned block: the spread must exceed LCAP
    scale = np.exp(np.linspace(-6.0, 6.0, k)).astype(F32)
    A = (rng.standard_normal((k, n)) * scale[:, None]).astype(F32)
    tau = np.ones(n, F32)
    r = float(math.sqrt(n / (n + k)))
    op = ProductOnlyOperator(A)
    metric, record = sc.construct_spatial_full(op.matvec, op.rmatvec, k, n,
                                               jnp.asarray(tau), r,
                                               layout=("soc",))
    values = np.concatenate([[float(metric.a)], np.asarray(metric.b, np.float64)])
    spread = float(np.log(values.max() / values.min()))
    print(f"log spread {spread:.4f} against the cap {sc.LCAP:.4f}")
    assert spread <= sc.LCAP + 1e-3, "the condition cap was not enforced"
    G_hat = np.asarray(sc.block_moment(op.matvec, op.rmatvec, k, n, jnp.asarray(tau)),
                       np.float64)
    ra, rb, _rQ, _re = reference_solve_cone(G_hat, r)
    ref_values = np.concatenate([[ra], rb])
    ref_spread = float(np.log(ref_values.max() / ref_values.min()))
    assert abs(spread - ref_spread) <= 1e-3, \
        "the cap is enforced differently from the archive"


def test_the_moment_floor_is_reported_rather_than_hidden():
    """A slightly indefinite moment is floored, and the floor is a reported fact."""
    rng = np.random.default_rng(41)
    # n < k, so A T A^T has rank at most n and the moment is genuinely singular:
    # every probe image lies in the range of A, so the estimate has rank at
    # most n as well. With n = 6 and k = 10 four of its eigenvalues are zero up
    # to float32 noise, and some of those come out slightly NEGATIVE, which is
    # the case the floor exists for.
    k, n = 10, 6
    A, tau = instance(rng, n, k)
    r = float(math.sqrt(n / (n + k)))
    op = ProductOnlyOperator(A)
    _metric, record = sc.construct_spatial_full(op.matvec, op.rmatvec, k, n,
                                                jnp.asarray(tau), r,
                                                layout=("soc",))
    print(f"floor active on {record['moment_floor_active']} of {k} energies, "
          f"worst raw eigenvalue {record['moment_min_eigenvalue']:.3e}")
    assert "moment_floor_active" in record
    assert "moment_min_eigenvalue" in record
    assert record["moment_floor_active"] > 0, \
        "this fixture no longer produces a moment the floor has to act on"
    assert record["moment_min_eigenvalue"] < 0.0, \
        "the floor is reported but nothing was actually negative"


def test_the_record_says_the_construction_is_conditional_on_T():
    rng = np.random.default_rng(51)
    k, n = 6, 24
    A, tau = instance(rng, n, k)
    op = ProductOnlyOperator(A)
    _m, record = sc.construct_spatial_full(op.matvec, op.rmatvec, k, n,
                                           jnp.asarray(tau), 0.7,
                                           layout=("soc",))
    assert "conditional" in record and "FIXED" in record["conditional"]
    assert record["dtype"] == "float32", record["dtype"]
    assert "probe estimate" in record["moment"] and record["sketch_probes"] == sc.default_probes(k)


# ---------------------------------------------------------------------------
# the whole path, with entries blocked throughout
# ---------------------------------------------------------------------------
def test_the_constructed_metric_drives_the_existing_weighted_update():
    """`(A, A^T) -> (a, b, Q) -> the existing weighted SOC update`, no entries."""
    rng = np.random.default_rng(61)
    k, n = 17, 51
    A, tau = instance(rng, n, k)
    r = float(math.sqrt(n / (n + k)))
    op = ProductOnlyOperator(A)
    metric, record = sc.construct_spatial_full(op.matvec, op.rmatvec, k, n,
                                               jnp.asarray(tau), r,
                                               layout=("soc",))
    v = jnp.asarray(rng.standard_normal(k), jnp.float32)
    out = ss.spatial_full_moreau(None, v, jnp.float32(1.0), ((0, 1, metric),))
    assert np.all(np.isfinite(np.asarray(out)))
    # the same update through the primitive's own entry point, as a control
    direct, _status = ss.project_polar_step(jnp.reshape(v, (1, -1)), metric)
    assert np.allclose(np.asarray(out), np.asarray(direct)[0], rtol=1e-5,
                       atol=1e-6)
    p = sc.default_probes(k)
    assert record["products"]["total_operator_applications"] == p
    assert record["products"]["adjoint_applications"] == 0
    print(f"constructed and applied with {p} forward applications, "
          f"energy {record['construction_energy']:.6f}")
