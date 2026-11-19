"""An anchor at return under the residual criterion.

With a strictly feasible anchor, the returned point is the mixture with the
smallest weight that makes the objective finite, and the same residual test
decides the status there.  No anchor, or a point already in the domain, leaves
the returned point unchanged.
"""
import jax.numpy as jnp
import numpy as np

import ocs


def _family():
    # minimize -sum(log x) over the box [0, 1]: the optimum is x = 1, and the
    # log's domain requires every entry to be positive.
    x = ocs.Variable(3)
    return ocs.minimize([ocs.box(x, 0.0, 1.0), ocs.log_utility(x, 1.0)])


def test_the_mixture_moves_only_as_far_as_the_domain_requires():
    comp = _family().compile(tol=1e-3, accuracy="relative_residuals")
    dense = comp._resolve_dense({})
    anchor = jnp.asarray([0.5, 0.5, 0.5], jnp.float32)
    bad = jnp.asarray([0.5, -0.1, 0.3], jnp.float32)
    mixed, theta = comp._anchor_finite(bad, anchor, dense)
    # (1 - theta)(-0.1) + 0.5 theta > 0 exactly when theta > 1/6.
    assert 1.0 / 6.0 < float(theta) < 0.17
    assert np.all(np.asarray(mixed) > 0)
    good = jnp.asarray([0.5, 0.2, 0.3], jnp.float32)
    unchanged, theta0 = comp._anchor_finite(good, anchor, dense)
    assert float(theta0) == 0.0
    np.testing.assert_array_equal(np.asarray(unchanged), np.asarray(good))


def test_a_solve_with_an_anchor_returns_a_point_in_the_domain():
    comp = _family().compile(tol=1e-3, accuracy="relative_residuals")
    sol = comp.solve_instance({}, anchor=jnp.asarray([0.5, 0.5, 0.5], jnp.float32))
    assert sol.accuracy_criterion == "relative_residuals"
    assert sol.status == "solved"
    assert sol.anchor_theta is not None
    assert np.all(np.asarray(sol.x) > 0)
    np.testing.assert_allclose(np.asarray(sol.x), [1, 1, 1], atol=5e-3)
    plain = comp.solve_instance({})
    assert plain.anchor_theta is None
