"""The user-selectable algorithm (``variant``) and stopping test (``accuracy``) of the release (2026-11-17).

Defaults: plain PDHG (``pdhg_variant="standard"``) and the residual test (``accuracy="relative_residuals"``).
Options: ``variant="halpern"``, ``variant="pdhg_admm"``, ``variant="streaming"`` (imaging model only), and
``accuracy="objective_gap"`` (the certified gap).
"""
import jax.numpy as jnp
import numpy as np
import pytest
import ocs


def _closed_form_family(kind):
    x = ocs.Variable(3)
    op = ocs.LinearOperator.from_forward(lambda z: jnp.array([1., 2., 3.]) * z, n=3, m=3)
    first = ocs.nonneg(x) if kind == "nonneg" else ocs.l1(x, .2)
    return ocs.minimize([first, ocs.least_squares(op @ x - ocs.Parameter("b"))])


A3 = np.array([1., 2., 3.])
B3 = np.array([1., -1., 3.], dtype=np.float32)


def _expected(kind):
    if kind == "nonneg":
        return np.maximum(B3 / A3, 0)
    return np.sign(B3 / A3) * np.maximum(np.abs(B3 / A3) - .2 / (A3 * A3), 0)


def _tv_family(n=120, lam=0.5, box=False, seed=0):
    rng = np.random.default_rng(seed)
    truth = np.repeat(rng.standard_normal(6), n // 6)
    b = jnp.asarray(truth + 0.3 * rng.standard_normal(n), jnp.float32)
    D = jnp.asarray(np.diff(np.eye(n), axis=0), jnp.float32)
    G = ocs.LinearOperator.from_forward(lambda v: D @ v, n=n, m=n - 1)
    eye = ocs.LinearOperator.from_forward(lambda v: v, n=n, m=n)
    x = ocs.Variable(n)
    terms = [ocs.least_squares(eye @ x - ocs.Parameter("b")), ocs.group_l2(G @ x, lam=lam, group_size=1)]
    if box:
        terms = [ocs.box(x, 0.0, 1.0)] + terms
    return ocs.minimize(terms), {"b": b}


def _tv_objective(xv, b, lam):
    xv = np.asarray(xv, np.float64)
    return 0.5 * np.sum((xv - np.asarray(b, np.float64)) ** 2) + lam * np.sum(np.abs(np.diff(xv)))


def test_defaults_are_plain_pdhg_and_the_residual_test():
    comp = _closed_form_family("nonneg").compile(tol=1e-5, max_blocks=1000)
    assert comp.meta["pdhg_variant"] == "standard"
    sol = comp.solve_instance({"b": B3})
    assert sol.status == "solved"
    assert sol.accuracy_criterion == "relative_residuals"
    np.testing.assert_allclose(sol.x, _expected("nonneg"), rtol=5e-5, atol=3e-6)


@pytest.mark.parametrize("kind", ["nonneg", "l1"])
@pytest.mark.parametrize("variant", [None, "pdhg", "halpern"])
@pytest.mark.parametrize("accuracy", [None, "relative_residuals", "objective_gap"])
def test_variant_and_accuracy_reach_the_closed_form_optimum(kind, variant, accuracy):
    # The certified gap is asked at 1e-4: in float32 the Halpern iterate's gap on the l1 instance levels off at
    # 1.6e-5 (residual 1.5e-6) and the run reports "stalled" at 1e-5, which is the honest outcome, not a pass.
    gap = accuracy == "objective_gap"
    kw = dict(tol=1e-4 if gap else 1e-5, max_blocks=2000)
    if accuracy is not None:
        kw["accuracy"] = accuracy
    comp = _closed_form_family(kind).compile(variant=variant, **kw)
    assert comp.meta["pdhg_variant"] == ("halpern" if variant == "halpern" else "standard")
    sol = comp.solve_instance({"b": B3})
    assert sol.status == "solved"
    assert sol.accuracy_criterion == (accuracy or "relative_residuals")
    np.testing.assert_allclose(sol.x, _expected(kind), rtol=1e-3 if gap else 1e-4, atol=1e-4 if gap else 1e-5)


def test_halpern_conflict_and_unknown_variant_raise():
    fam = _closed_form_family("nonneg")
    with pytest.raises(ValueError, match="conflicts"):
        fam.compile(variant="halpern", pdhg_variant="standard")
    with pytest.raises(ValueError, match="variant must be"):
        fam.compile(variant="adam")


def test_streaming_on_a_general_family_raises_and_names_the_supported_class():
    with pytest.raises(NotImplementedError, match="StreamingImaging"):
        _closed_form_family("nonneg").compile(variant="streaming")
    import ocs.variants as V
    assert V.StreamingImaging.__name__ == "StreamingImaging"


@pytest.mark.parametrize("box", [False, True])
def test_pdhg_admm_meets_the_residual_test_and_agrees_with_pdhg(box):
    fam, data = _tv_family(box=box)
    plain = fam.compile(tol=1e-4, max_blocks=20000).solve_instance(data)
    comp = fam.compile(variant="pdhg_admm", tol=1e-4, admm_start=200, admm_rho=1.0)
    sol = comp.solve_instance(data)
    assert plain.status == "solved" and sol.status == "solved"
    assert sol.residual <= 1e-4
    info = sol.variant_info
    assert info["variant"] == "pdhg_admm" and info["pdhg_iters"] + info["admm_iters"] == sol.iters
    cert = comp.certificate(sol.x, sol.y, data)
    assert max(cert["r_primal"], cert["r_dual"]) <= 1e-4
    if box:
        assert float(np.min(sol.x)) >= -1e-4 and float(np.max(sol.x)) <= 1 + 1e-4
    J0, J1 = _tv_objective(plain.x, data["b"], 0.5), _tv_objective(sol.x, data["b"], 0.5)
    assert abs(J1 - J0) <= 1e-3 * abs(J0)


def test_pdhg_admm_returns_the_pdhg_point_when_pdhg_meets_the_test_first():
    fam, data = _tv_family()
    sol = fam.compile(variant="pdhg_admm", tol=1e-3, admm_start=20000).solve_instance(data)
    assert sol.status == "solved" and sol.variant_info["admm_iters"] == 0


def test_pdhg_admm_needs_a_non_quadratic_term():
    x = ocs.Variable(3)
    op = ocs.LinearOperator.from_forward(lambda z: z, n=3, m=3)
    fam = ocs.minimize([ocs.least_squares(op @ x - ocs.Parameter("b"))])
    with pytest.raises(ValueError, match="not a sum of squares"):
        fam.compile(variant="pdhg_admm")


def test_the_hybrid_is_exported_as_product_cg_and_the_former_name_warns():
    # Renamed 2026-12-08: the class uses the imaging operators' structure, so "OperatorOnly" was wrong.
    import ocs.variants as variants
    from ocs.solver.imaging_hybrid_productcg import ProductCGHybrid
    assert "ProductCGHybrid" in variants.__all__ and "OperatorOnlyHybrid" not in variants.__all__
    assert variants.ProductCGHybrid is ProductCGHybrid and ProductCGHybrid.structure_using
    with pytest.warns(DeprecationWarning, match="ProductCGHybrid"):
        assert variants.OperatorOnlyHybrid is ProductCGHybrid
