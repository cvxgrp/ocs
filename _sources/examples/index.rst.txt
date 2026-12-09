.. _examples:

Examples
========

Hello world
-----------

The following code minimizes :math:`(1/2)\|Kx - b\|_2^2` subject to
:math:`x \geq 0`, with :math:`K = \mathbf{diag}(1, 2, 3)` given as a function.

.. code-block:: python

   import jax.numpy as jnp
   import ocs

   weights = jnp.array([1.0, 2.0, 3.0])
   K = ocs.LinearOperator.from_forward(lambda v: weights * v, n=3, m=3)
   x = ocs.Variable(3)
   family = ocs.minimize([ocs.nonneg(x), ocs.least_squares(K @ x - ocs.Parameter("b"))])
   compiled = family.compile(tol=1e-3)
   sol = compiled.solve_instance({"b": jnp.array([-1.0, 2.0, 3.0])})
   print(sol.status, sol.x)   # solved [0. 1. 1.]

``from_forward`` builds the adjoint of a JAX-linear function by automatic
differentiation.
A subclass of ``ocs.LinearOperator`` can instead supply ``matvec`` and
``rmatvec`` directly.
The same example with its checks, a batch of instances, and the certified gap
is `examples/hello_world.py
<https://github.com/cvxgrp/ocs/blob/main/examples/hello_world.py>`_.

CVXPY
-----

Importing ``ocs.cvxpy_mf`` adds the solve method ``"OCS"`` to CVXPY, so a
problem written in CVXPY is solved with OCS without forming its constraint
matrix.

.. code-block:: python

   import cvxpy as cp
   import numpy as np
   import ocs.cvxpy_mf

   x = cp.Variable(3)
   prob = cp.Problem(cp.Minimize(cp.sum_squares(x - np.array([-1.0, 2.0, 3.0]))), [x >= 0])
   prob.solve(method="OCS", tol=1e-3)
   print(prob.status, x.value)   # optimal [0. 2. 3.]

How the method works, what it writes back, and the cones it handles are in
:ref:`guide:CVXPY`.

Accuracy
--------

By default a point is accepted when the relative primal and dual residuals of
an exact subgradient pair, built from the returned point by one proximal
evaluation per block, are at most ``tol``.
The option ``compile(accuracy="objective_gap")`` accepts instead on a
certified relative gap between the objective and a dual lower bound.
``sol.status`` is ``solved`` when the selected test passed, and
``sol.accuracy_criterion`` names the test.
The default tolerance is ``tol=1e-3``.
The tests are described in full in :ref:`guide:Accuracy`.

More examples
-------------

The :doc:`user guide </guide>` solves a bounded least-squares problem, and
:doc:`/quadratic_transport` solves dense quadratic optimal transport, one
problem at a time and as a batch.
