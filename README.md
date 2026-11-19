# OCS: Operator-native Convex Solver

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

OCS is a numerical optimization package for solving large-scale convex
problems on GPUs, in which each linear operator is given only as a function.
The current version is `0.3.9`.

The full documentation is in [docs/guide.md](docs/guide.md).

If you wish to cite OCS, see [Citing](#citing).

## Overview

OCS solves problems of the form

```
minimize    f_1(K_1 x + b_1) + ... + f_B(K_B x + b_B)
```

with variable `x in R^n`. Each `K_i` is a linear operator, which OCS reaches
only through the products `K_i x` and `K_i^T y`, so its matrix is never
formed. Each `f_i` is a closed convex function from a library of proximal
blocks, and each `b_i` is a data vector. A problem family, with fixed
operators and changing data, is compiled once and then solved for many
instances, one at a time or as a batch. OCS uses the primal-dual hybrid
gradient method (PDHG) with a matrix-free equilibration, and it accepts a
point when the relative residuals of an exact subgradient pair are within
the tolerance, or, as an option, when a certified objective gap is.

**Supported blocks:** linear equalities and inequalities, boxes, second-order,
semidefinite, exponential, and power cones, the l1, l2, and group l2 norms,
least squares, the pinball and logistic losses, and separable piecewise-linear
functions.

## Features

- Operators given only as functions, including in the equilibration and the stopping test
- Compile once, solve many: one family, many instances, one at a time or as a batch in one GPU call
- Scalar, diagonal, and full metrics for the proximal blocks, chosen per term
- Two stopping tests: the residual test (the default) and a certified objective gap
- Plain PDHG by default, with Halpern steps, PDHG followed by ADMM, and a streaming executor as variants
- Single precision by default, with `precision="float64"` for the iteration
- Apache 2.0 licensed

## Installation

OCS requires Python 3.12 and JAX 0.11.1. On an NVIDIA GPU, run

```
pip install "jax[cuda12]==0.11.1"
pip install ocsolver
```

and import it as `ocs`. For small problems on a CPU, install `jax==0.11.1`
in place of `jax[cuda12]==0.11.1`. This release was tested on NVIDIA
A100-SXM4-80GB GPUs. To install from source,

```
git clone https://github.com/cvxgrp/ocs.git
pip install ./ocs
```

## Hello world

The following code minimizes `(1/2)||Kx - b||_2^2` subject to `x >= 0`, with
`K = diag(1, 2, 3)` given as a function.

```python
import jax.numpy as jnp
import ocs

weights = jnp.array([1.0, 2.0, 3.0])
K = ocs.LinearOperator.from_forward(lambda v: weights * v, n=3, m=3)
x = ocs.Variable(3)
family = ocs.minimize([ocs.nonneg(x), ocs.least_squares(K @ x - ocs.Parameter("b"))])
compiled = family.compile(tol=1e-3)
sol = compiled.solve_instance({"b": jnp.array([-1.0, 2.0, 3.0])})
print(sol.status, sol.x)   # solved [0. 1. 1.]
```

`from_forward` builds the adjoint of a JAX-linear function by automatic
differentiation. A subclass of `ocs.LinearOperator` can instead supply
`matvec` and `rmatvec` directly. The same example with its checks, a batch of
instances, and the certified gap is
[examples/hello_world.py](examples/hello_world.py).

## Accuracy

By default a point is accepted when the relative primal and dual residuals of
an exact subgradient pair, built from the returned point by one proximal
evaluation per block, are at most `tol`. The option
`compile(accuracy="objective_gap")` accepts instead on a certified relative
gap between the objective and a dual lower bound. `sol.status` is `solved`
when the selected test passed, and `sol.accuracy_criterion` names the test.
The default tolerance is `tol=1e-3`. The tests are described in full in
[docs/guide.md](docs/guide.md#accuracy).

## Interfaces

The native interface is the one above: operators, proximal blocks, and
`ocs.minimize`. `ocs.cvxpy_mf` solves a CVXPY problem without forming its
constraint matrix, and `ocs.cvxpy_harness` is a validation harness that checks
small problems against a reference solver. Both need the `validation` extra,
`pip install "ocsolver[validation]"`.

## Project structure

```
ocs/model/        the modeling layer (Variable, Parameter, minimize) and the compiler
ocs/solver/       the PDHG engine, the equilibration and metric construction, the stopping tests,
                  and the variants (pdhg_admm, the imaging streaming executor)
ocs/operators/    the built-in linear operators
ocs/prox/         the library of proximal blocks
ocs/transport/    the specialized quadratic optimal transport solver
ocs/variants.py   the public entry points of the variants
ocs/cvxpy_mf/, ocs/cvxpy_harness/   the CVXPY interfaces
examples/, docs/, tests/
```

## Tests and bug reports

Run the tests from the cloned repository with `python -m pytest tests`.
Please report issues via the GitHub issue tracker, with the output of
`python -c "import ocs; print(ocs.__version__)"`, the fields `status`,
`accuracy_criterion`, `accuracy_detail`, and `gap_history` of the returned
`Solution`, and a small problem that shows the issue.

## Citing

A paper describing OCS, by Miria Feng and Stephen Boyd, is in preparation.

## License

Apache 2.0. See [LICENSE](LICENSE).
