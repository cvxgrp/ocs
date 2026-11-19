"""Can a declared full metric pay for itself? (ocs.solver.metric_payoff, 2026-11-14)

The construction records, for every full group, how much any full metric
can improve the conditioning of the group's rows over the block's native
class (the bound) and how much the constructed one did (the gain), and
``metric_payoff`` rebuilds a term whose bound is below the
per-iteration cost ratio with its natural declaration.  These tests check the
arithmetic of the bound and the gain on matrices with known answers, that the bound separates
a family whose groups need a rotation from one whose groups need only a
coordinate scaling, that the rebuild happens exactly where predicted and is
recorded, that every product of the diagnostic is charged, and that the option
is refused off the construct path.  No assertion is about solve accuracy.
"""
import math

import jax.numpy as jnp
import numpy as np
import pytest

import ocs
from ocs.ir import Term
from ocs.prox import cones
from ocs.solver import metric_payoff as mp

pytestmark = pytest.mark.usefixtures("residual_criterion")

H3 = np.array([[1, 1, 1], [1, -1, 0], [1, 1, -2]], float)
H3 = H3 / np.linalg.norm(H3, axis=1, keepdims=True)          # an orthonormal mixing rotation


# ------------------------------------------------------------- the arithmetic
def test_whitening_of_a_rotated_moment_gains_what_a_diagonal_scaling_leaves():
    G = H3.T @ np.diag([1.0, 16.0, 81.0]) @ H3
    entry = mp.payoff_entry(G, np.linalg.inv(G), "diagonal", threshold=2.0)
    d = np.sqrt(np.diag(G))
    corr = G / np.outer(d, d)
    w = np.linalg.eigvalsh(corr)
    assert entry["after"] == pytest.approx(1.0, rel=1e-9)
    assert entry["before"] == pytest.approx(math.sqrt(w[-1] / w[0]), rel=1e-9)
    assert entry["gain"] == pytest.approx(entry["before"], rel=1e-9) == entry["bound"]
    assert entry["bound"] > 2.0 and entry["predicted"] == mp.MAY_PAY


def test_an_axis_aligned_moment_gains_nothing_over_a_diagonal_scaling():
    G = np.diag([1.0, 16.0, 81.0])
    entry = mp.payoff_entry(G, np.linalg.inv(G), "diagonal", threshold=2.0)
    assert entry["before"] == pytest.approx(1.0) and entry["after"] == pytest.approx(1.0)
    assert entry["bound"] == pytest.approx(1.0) and entry["predicted"] == mp.CANNOT_PAY


def test_against_a_scalar_class_the_spread_itself_is_the_gain():
    G = np.diag([1.0, 16.0, 81.0])
    entry = mp.payoff_entry(G, np.linalg.inv(G), "scalar")
    assert entry["bound"] == pytest.approx(9.0) and entry["gain"] == pytest.approx(9.0)
    assert entry["predicted"] is None and entry["threshold"] is None


def test_a_partial_whitening_reports_what_is_left():
    G = np.diag([1.0, 100.0])
    M = np.diag([1.0, 1.0 / 25.0])          # whitens a spread of 100 down to 4
    entry = mp.payoff_entry(G, M, "scalar")
    assert entry["bound"] == pytest.approx(10.0) and entry["after"] == pytest.approx(2.0)
    assert entry["gain"] == pytest.approx(5.0)          # the construction reached half the bound


def test_a_zero_row_is_measured_on_the_range():
    G = np.diag([0.0, 1.0, 16.0])          # a coordinate no row of K reaches
    scalar = mp.payoff_entry(G, np.diag([1.0, 1.0, 1.0 / 16.0]), "scalar")
    assert scalar["rank"] == 2 and scalar["bound"] == pytest.approx(4.0)
    assert scalar["after"] == pytest.approx(1.0)
    diagonal = mp.payoff_entry(G, np.eye(3), "diagonal", threshold=1.5)
    assert diagonal["bound"] == pytest.approx(1.0) and diagonal["predicted"] == mp.CANNOT_PAY



def test_a_stacked_metric_is_refused_rather_than_misread():
    G = np.diag([1.0, 4.0])
    with pytest.raises(ValueError, match="same k x k"):
        mp.payoff_entry(G, np.eye(2)[None], "scalar")


# --------------------------------------------------------------- the families
def _mixed_rows(mixing, groups, n, rng):
    """Rows in 3-row groups, each a fixed 3 x 3 mixing of independent rows, so
    the pooled moment of the groups is about groups * n * mixing mixing^T."""
    return np.vstack([mixing @ rng.normal(size=(3, n)) for _ in range(groups)])


def quadratic_family(mixing, groups=8, n=60, seed=0):
    """A separable quadratic term. Its native class is diagonal, and a full
    shape of block size 3 is a valid metric for it."""
    rng = np.random.default_rng(seed)
    K1 = _mixed_rows(mixing, groups, n, rng)
    x = ocs.Variable(n)
    return ocs.minimize([Term(ocs.Identity(n), ocs.SumSquares().scaled(0.5)),
                         ocs.sum_squares(ocs.Dense(K1) @ x + ocs.Parameter("l1"))])


def grouped_family(mixing, groups=8, n=60, seed=0):
    """A group-lasso term. It is a rotation-invariant norm block, and its native
    class is one scalar for the term."""
    rng = np.random.default_rng(seed)
    K1 = _mixed_rows(mixing, groups, n, rng)
    x = ocs.Variable(n)
    return ocs.minimize([Term(ocs.Identity(n), ocs.SumSquares().scaled(0.5)),
                         ocs.group_l2(ocs.Dense(K1) @ x + ocs.Parameter("l1"),
                                      lam=0.9, group_size=3)])


ROTATED = H3.T @ np.diag([1.0, 4.0, 9.0]) @ H3     # correlated rows: only a rotation whitens them
ALIGNED = np.diag([1.0, 4.0, 9.0])                 # uncorrelated rows: a coordinate scaling does
ISOTROPIC = np.eye(3)                              # nothing to whiten


def quadratic(mixing, **kw):
    return quadratic_family(mixing).compile(equilibrate="construct", max_blocks=2, tol=1e-3,
                                            metric_classes={0: ("full", "term", 3)}, **kw)


def grouped(mixing, **kw):
    return grouped_family(mixing).compile(equilibrate="construct", max_blocks=2, tol=1e-3,
                                          metric_classes={0: ("full", "term")}, **kw)


def payoff(comp):
    return comp.meta["metric_construction"]["payoff"]


def test_against_the_diagonal_class_the_gain_separates_rotated_from_aligned_rows():
    r, a = payoff(quadratic(ROTATED)), payoff(quadratic(ALIGNED))
    tr, ta = r["terms"][0], a["terms"][0]
    assert tr["comparator"] == ta["comparator"] == "diagonal" and tr["k"] == ta["k"] == 3
    assert tr["bound"] > 2.0 > ta["bound"]
    assert tr["gain"] > 2.0                 # the constructed metric reached past the threshold
    assert r["threshold"] is None and tr["predicted"] is None   # reported, never acted on


def test_against_the_scalar_class_any_spread_is_gain_and_isotropic_rows_have_none():
    terms = [payoff(grouped(m))["terms"][0] for m in (ROTATED, ALIGNED, ISOTROPIC)]
    assert [t["comparator"] for t in terms] == ["scalar"] * 3 and terms[0]["k"] == 3
    assert min(terms[0]["bound"], terms[1]["bound"]) > 2.0 > terms[2]["bound"]


def test_without_the_option_every_declaration_is_honored():
    comp = quadratic(ALIGNED)
    report = comp.meta["metric_construction"]
    assert report["regime"] == "geodesic" and "declined" not in report["payoff"]
    assert "block_metrics" in comp.meta          # the full shape was handed to the compiler


@pytest.mark.parametrize("build, mixing, natural", [
    (quadratic, ALIGNED, ["diagonal", "per_block"]),
    (grouped, ISOTROPIC, ["scalar", "term"])])
def test_a_full_group_that_does_not_pay_is_rebuilt_natural_and_recorded(build, mixing, natural):
    comp = build(mixing, metric_payoff=2.0)
    report = comp.meta["metric_construction"]
    assert report["payoff"]["declined"] == [0]
    assert report["payoff"]["declined_to"] == {0: natural}
    assert report["payoff"]["terms"][0]["predicted"] == mp.CANNOT_PAY
    assert report["natural_declaration"] is True and report["regime"] == "smfe"


@pytest.mark.parametrize("build, mixing", [(quadratic, ROTATED), (grouped, ALIGNED)])
def test_a_full_group_that_pays_is_kept(build, mixing):
    comp = build(mixing, metric_payoff=2.0)
    report = comp.meta["metric_construction"]
    assert report["payoff"]["declined"] == [] and report["payoff"]["terms"][0]["predicted"] == mp.MAY_PAY
    assert report["regime"] == "geodesic"


def test_every_product_of_the_diagnostic_is_charged():
    products = quadratic(ROTATED, metric_updates=12).meta["metric_construction"]["operator_products"]
    assert products["payoff"] == mp.PAYOFF_PROBES
    assert products["total"] == products["gradient"] + products["normalization"] + mp.PAYOFF_PROBES


def test_a_spatial_full_cone_reports_its_gain_against_the_scalar_class():
    rng = np.random.default_rng(3)
    n = 24
    A = rng.normal(size=(n, n)).astype(np.float32)
    P = np.eye(n, dtype=np.float32) * np.float32(1e-2)
    c = rng.normal(size=n).astype(np.float32)
    cone = np.vstack([np.zeros((1, n), np.float32), A])
    term = Term(ocs.Dense(cone), cones.SecondOrderCone(),
                lambda _d: jnp.asarray(np.concatenate([[1.0], np.zeros(n)]).astype(np.float32)))
    prob = ocs.minimize([Term(ocs.Identity(n), ocs.Quadratic(P, c)), term])
    comp = prob.compile(equilibrate="construct", metric_classes={0: "spatial_full"},
                        tol=1e-3, max_blocks=2)
    entry = comp.meta["metric_construction"]["payoff"]["terms"][0]
    assert entry["comparator"] == "scalar" and entry["k"] == n + 1
    assert entry["gain"] > 1.0 and math.isfinite(entry["after"])


# ------------------------------------------------------------------ refusals
@pytest.mark.parametrize("bad", [0.5, -1.0, float("nan"), float("inf"), True, "2"])
def test_the_threshold_must_be_a_finite_number_at_least_one(bad):
    with pytest.raises(ValueError, match="metric_payoff"):
        grouped(ROTATED, metric_payoff=bad)


def test_the_option_is_refused_off_the_construct_path():
    prob = grouped_family(ROTATED)
    with pytest.raises(ValueError, match="metric_payoff"):
        prob.compile(equilibrate="sgd", max_blocks=2, tol=1e-3, metric_payoff=2.0)
