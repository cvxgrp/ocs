.. image:: _static/ocs_wordmark.svg
  :width: 420
  :alt: OCS
  :align: center
  :target: https://github.com/cvxgrp/ocs

.. title:: OCS

.. rst-class:: ocs-tagline

**A scalable, fast, high-throughput GPU solver.**

OCS (Operator-native Convex Solver) is a numerical optimization package for
solving large-scale convex problems on GPUs and CPUs without code changes.
Each linear operator is given only by its forward and adjoint map, which
enables efficient GPU parallelism at scale, speed, and batch high-throughput.
This software is quite preliminary, and the current version is |release|.
We will post a long paper describing the method.

OCS can also be called from `CVXPY <https://www.cvxpy.org/>`_: after
``import ocs.cvxpy_mf``, ``problem.solve(method="OCS")`` solves a CVXPY
problem with OCS (see :ref:`examples/index:CVXPY`).
The code is available on `GitHub <https://github.com/cvxgrp/ocs>`_.
It solves problems of the form

.. math::
  \begin{array}{ll}
  \mbox{minimize} & f_1(K_1 x + b_1) + \cdots + f_B(K_B x + b_B)
  \end{array}

over the variable

.. list-table::
   :widths: 20 50
   :class: ocs-data
   :header-rows: 0

   * - :math:`x \in \mathbf{R}^n`
     - primal variable

with data, for each block :math:`i = 1, \ldots, B`,

.. list-table::
   :widths: 20 50
   :class: ocs-data
   :header-rows: 0

   * - :math:`K_i \in \mathbf{R}^{m_i \times n}`
     - linear operator, given only by its products :math:`K_i x` and
       :math:`K_i^T y`, see :ref:`guide:Operators`
   * - :math:`b_i \in \mathbf{R}^{m_i}`
     - data vector
   * - :math:`f_i : \mathbf{R}^{m_i} \to \mathbf{R} \cup \{+\infty\}`
     - closed convex function from a library of proximal blocks, see
       :ref:`guide:Proximal blocks`

OCS reaches each :math:`K_i` only through the products :math:`K_i x` and
:math:`K_i^T y` on its default path, so its matrix is never formed.
The few options that read more are listed in :ref:`guide:Accuracy`.
A problem family, with fixed operators and changing data, is compiled once
and then solved for many instances, one at a time or as a batch.
OCS uses the primal-dual hybrid gradient method (PDHG) with a matrix-free
equilibration.

At termination, ``sol.status`` is ``solved`` when the returned point passed
the selected :ref:`stopping test <guide:Accuracy>`.
By default a point is accepted when the relative primal and dual residuals
of an exact subgradient pair, built from the returned point by one proximal
evaluation per block, are at most ``tol``.
The option ``compile(accuracy="objective_gap")`` accepts instead on a
certified relative gap between the objective and a dual lower bound, and
``sol.accuracy_criterion`` names the test that was applied.
The default tolerance is ``tol=1e-3``.

Features
--------

* **Operator-native**: each operator is a function. On the default path it is
  reached only through its forward and adjoint products, and no array, class
  or declared fact of an operator is read. See :ref:`guide:Accuracy` for the
  opt-in paths that read more.
* **Built for GPUs**: OCS runs on JAX, with the iterates in single precision
  on an NVIDIA GPU, and small problems also run on a CPU.
* **Compile once, solve many**: a family is compiled once, and each instance
  is a change of data, solved alone or with a whole batch in one GPU call.
* **Matrix-free equilibration**: the stochastic matrix-free method of Diamond
  and Boyd, from operator products alone, with richer per-term metrics on
  request, see :ref:`guide:Scaling`.
* **Two stopping tests**: the relative residuals of an exact subgradient pair
  by default, and a certified objective gap as an option.
* **Variants**: plain PDHG by default, PDHG with Halpern steps and restarts,
  PDHG followed by ADMM, and a streaming executor for the largest imaging
  problems, see :ref:`guide:Algorithm and variants`.
* **Proximal blocks**: linear equalities and inequalities, boxes,
  second-order, semidefinite, exponential, and power cones, the l1, l2, and
  group l2 norms, least squares, the pinball and logistic losses, and
  separable piecewise-linear functions.
* **CVXPY**: after ``import ocs.cvxpy_mf``, ``problem.solve(method="OCS")``
  solves a CVXPY problem with OCS, without forming its constraint matrix
  and without changing CVXPY, see :ref:`guide:CVXPY`.
* **Free and open source**: distributed under the
  `Apache 2.0 license <https://github.com/cvxgrp/ocs/blob/main/LICENSE>`_.

Development
-----------

OCS is written by Miria Feng and Stephen Boyd.
Bug reports and questions are welcome on the
`GitHub issue tracker <https://github.com/cvxgrp/ocs/issues>`_, see
:doc:`help </help/index>`.

Citing
------

The paper describing OCS, by Miria Feng and Stephen Boyd, is in preparation,
see :doc:`citing </citing/index>`.

.. toctree::
   :hidden:
   :maxdepth: 2

   install/index
   examples/index
   User guide <guide>
   quadratic_transport
   help/index
   citing/index
