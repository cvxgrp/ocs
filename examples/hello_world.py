"""Small installed-package example: operator input and compile-once batches.

The first solve below is the hello world of the documentation
(docs/src/examples), here with its checks, a batch, and the certified gap.
No repository data are needed.

WHAT ``solved`` MEANS HERE.  Since 0.3.9 the default stopping criterion is
the relative residuals: one proximal evaluation per block, at a step set by
the returned point and the data, gives an exact subgradient pair, and the
point is accepted when the relative primal and dual residuals of that pair
are both at most ``tol``.  The test names only the returned pair and the
problem data, so another solver can be held to the same test.  It bounds the
residuals of the optimality conditions, not the objective error.

Pass ``accuracy="objective_gap"`` to ``compile`` to accept instead on a
certified objective gap: a strict lower bound on the optimal value at the
returned point, with the relative gap to the objective value within ``tol``.
"""
import numpy as np
import jax.numpy as jnp
import ocs

TOL = 1e-3

weights = jnp.array([1.0, 2.0, 3.0])
K = ocs.LinearOperator.from_forward(lambda v: weights * v, n=3, m=3)
x = ocs.Variable(3)
b = ocs.Parameter("b")
family = ocs.minimize([
    ocs.nonneg(x),
    ocs.least_squares(K @ x - b),
])
compiled = family.compile(tol=TOL)
sol = compiled.solve_instance({"b": jnp.array([-1.0, 2.0, 3.0])})
print(sol.status, sol.accuracy_criterion, sol.residual, sol.x)
assert sol.status == "solved"
# The criterion that awarded `solved`, and the quantity it tested.
assert sol.accuracy_criterion == "relative_residuals"
assert sol.residual <= TOL
np.testing.assert_allclose(sol.x, [0, 1, 1], atol=3e-3)

# The same criterion on a batch: no row is accepted on a test the single
# solve would have refused.
results = compiled.solve_many_results({
    "b": jnp.array([[-1.0, 2.0, 3.0], [2.0, -2.0, 6.0]])
})
for result, expected in zip(results, ([0, 1, 1], [2, 0, 2])):
    print(result.status, result.accuracy_criterion, result.iters, result.residual, result.x)
    assert result.status == "solved"
    assert result.accuracy_criterion == "relative_residuals"
    assert result.residual <= TOL
    np.testing.assert_allclose(result.x, expected, atol=3e-3)

# The certified gap, selected when compiling.
gap = family.compile(tol=TOL, accuracy="objective_gap")
certified = gap.solve_instance({"b": jnp.array([-1.0, 2.0, 3.0])})
print(certified.status, certified.accuracy_criterion, certified.objective_gap)
assert certified.accuracy_criterion == "objective_gap"
assert certified.objective_gap is not None and certified.objective_gap <= TOL
assert certified.objective_lower_bound <= certified.objective_primal_value
