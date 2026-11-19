"""compile(precision="float64"): float64 iterates from float32 data, setup and scaling.

The family is the SOC ball of tests/test_spatial_full_construct_class.py: minimize
c^T x + (mu/2)||x||^2 subject to ||A x||_2 <= 1.
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

import ocs
from ocs.ir import Term
from ocs.prox import cones

F32 = np.float32


def ball(n=16, seed=3):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=n).astype(F32)
    A = rng.normal(size=(n, n)).astype(F32)
    P = np.zeros((n, n), F32)
    np.fill_diagonal(P, F32(1e-2))
    cone = np.vstack([np.zeros((1, n), F32), A])
    term = Term(ocs.Dense(cone), cones.SecondOrderCone(),
                lambda _d: jnp.asarray(np.concatenate([[1.0], np.zeros(n)]).astype(F32)))
    return ocs.minimize([Term(ocs.Identity(n), ocs.Quadratic(P, c)), term])


def compiled(**kw):
    return ball().compile(tol=1e-4, block=100, max_blocks=2000,
                          accuracy="relative_residuals", **kw)


def test_default_is_float32():
    comp = compiled()
    assert comp.meta["precision"] == "float32"
    s = comp.solve_instance({})
    assert s.x.dtype == jnp.float32


def test_float64_iterates_and_x64_restored():
    comp = compiled(precision="float64")
    assert comp.meta["precision"] == "float64"
    s = comp.solve_instance({})
    assert s.x.dtype == jnp.float64 and s.y.dtype == jnp.float64
    assert s.status == "solved"
    assert jnp.zeros(2).dtype == jnp.float32          # x64 is off again outside the solve


def test_float64_solves_what_float32_solves():
    s32 = compiled().solve_instance({})
    s64 = compiled(precision="float64").solve_instance({})
    assert s32.status == s64.status == "solved"
    x32, x64 = np.asarray(s32.x, np.float64), np.asarray(s64.x, np.float64)
    assert np.linalg.norm(x64 - x32) <= 1e-2 * max(1.0, np.linalg.norm(x64))


def test_float64_warm_start_is_cast():
    comp = compiled(precision="float64")
    s = comp.solve_instance({}, warm_start=(None, jnp.zeros(comp.m, jnp.float32)))
    assert s.x.dtype == jnp.float64


def test_rejections():
    with pytest.raises(ValueError, match="precision must be"):
        compiled(precision="bfloat16")
    comp = compiled(precision="float64")
    with pytest.raises(ValueError, match="one instance at a time"):
        comp.solve_many({})
    with pytest.raises(ValueError, match="one instance at a time"):
        comp.solve_many_results({})
    gap = ball().compile(tol=1e-4, block=100, max_blocks=20, accuracy="objective_gap",
                         precision="float64")
    with pytest.raises(ValueError, match="residual criteria"):
        gap.solve_instance({})


def test_lone_least_squares_keeps_pdhg_under_float64():
    rng = np.random.default_rng(0)
    K = rng.normal(size=(20, 8)).astype(F32)
    b = rng.normal(size=20).astype(F32)
    prob = ocs.minimize([Term(ocs.Dense(K), ocs.SumSquares(), lambda _d: -jnp.asarray(b))])
    comp = prob.compile(tol=1e-4, precision="float64")
    assert comp.meta["precision"] == "float64"


def test_float64_with_a_forward_function_operator():
    # The paper's hello world: the operator is a forward function and its adjoint is its transpose.
    w = jnp.array([1.0, 2.0, 3.0])
    K = ocs.LinearOperator.from_forward(lambda v: w * v, n=3, m=3)
    x = ocs.Variable(3)
    b = ocs.Parameter("b")
    prob = ocs.minimize([ocs.nonneg(x), ocs.least_squares(K @ x - b)])
    # The release default is the residual test; named here because tests/conftest.py pins the
    # certified gap for files that name no criterion.
    s = prob.compile(tol=1e-3, accuracy="relative_residuals",
                     precision="float64").solve_instance({"b": jnp.array([-1.0, 2.0, 3.0])})
    assert s.status == "solved" and s.x.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(s.x), [0.0, 1.0, 1.0], atol=3e-3)


def test_transforms_keep_the_input_precision():
    from ocs.operators.transforms import GaussianBlur, InverseLaplacian
    for op in (GaussianBlur(16), InverseLaplacian(16)):
        assert op.matvec(jnp.ones(16, jnp.float32)).dtype == jnp.float32
        with jax.enable_x64(True):
            assert op.matvec(jnp.ones(16, jnp.float64)).dtype == jnp.float64


def test_float64_with_the_adaptive_weight():
    s = compiled(precision="float64", adaptive_omega=True).solve_instance({})
    assert s.x.dtype == jnp.float64 and s.status in ("solved", "inaccurate")
