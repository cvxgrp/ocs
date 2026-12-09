# OCS guide

This guide goes beyond the hello world: a second example, the variants of the
algorithm, batches, the built-in operators, the proximal blocks, the stopping
tests in full, the scaling, and the interfaces. The installation and the
hello world are on the Install and Examples pages of the documentation
(docs/src), and the README has the project structure.

## Example: bounded least squares

The following code solves a least-squares problem in which the variable is
constrained by lower and upper bounds.

```python
import numpy as np
import jax.numpy as jnp
import ocs

# Problem data.
m, n = 30, 20
np.random.seed(1)
A = jnp.asarray(np.random.randn(m, n), dtype=jnp.float32)
b = jnp.asarray(np.random.randn(m), dtype=jnp.float32)

# The operator, given only as a function that computes A @ v.
K = ocs.LinearOperator.from_forward(lambda v: A @ v, n=n, m=m)

# Construct the problem family: minimize (1/2)||Kx - b||_2^2 subject to 0 <= x <= 1.
x = ocs.Variable(n)
family = ocs.minimize([ocs.box(x, 0.0, 1.0), ocs.least_squares(K @ x - ocs.Parameter("b"))])

# Compile once, then solve an instance.
compiled = family.compile(tol=1e-3)
sol = compiled.solve_instance({"b": b})
print(sol.status)
print(sol.x)
```

`from_forward` builds the adjoint of a JAX-linear function by automatic
differentiation. A subclass of `ocs.LinearOperator` can instead supply
`matvec` and `rmatvec` directly.

## Algorithm and variants

The default algorithm is plain PDHG, with steps set by the equilibration. A variant is selected when compiling:

```python
compiled = family.compile(tol=1e-3)                       # plain PDHG, the default
compiled = family.compile(tol=1e-3, variant="halpern")    # PDHG with Halpern steps and restarts
compiled = family.compile(tol=1e-3, variant="pdhg_admm")  # PDHG followed by ADMM
```

- `variant="halpern"` averages each step with the start of a round of iterations and starts each round from the
  averages of the previous one. On the largest imaging problems it needs fewer iterations than plain PDHG.
- `variant="pdhg_admm"` runs PDHG for `admm_start` iterations (default 3100) and then ADMM with parameter `admm_rho`
  (default 0.1) from the point and duals PDHG reached. The least-squares terms stay in the x-update, a linear
  system solved by the conjugate gradient method from operator products, and every other term is split. It suits a
  least-squares term combined with a term that couples many entries of `x`, such as total variation.
- The streaming variant keeps the dual variable and the product temporaries in host memory and passes them through
  the device in slices. In this release it is available for the Fourier and total-variation imaging model, as
  `ocs.variants.StreamingImaging`, and `variant="streaming"` on another family raises an error.
  Its `solve` starts from zero, or from a supplied primal `x0` (a finite real vector of the volume's entries,
  used with zero duals), which is how the billion-voxel solve of the paper starts from a measurement-derived point.

Every variant accepts a point only by the stopping test of [Accuracy](#accuracy).

## Batches

A compiled family also solves a batch of instances in one GPU call,
`compiled.solve_many_results(data)`, where each row of the data is one
instance. Each returned `Solution` is held to the same test as
`solve_instance`.

For repeated dense quadratic optimal transport, a specialized solver is
described in [quadratic_transport.md](quadratic_transport.md).

## Operators

Built-in operators include the subsampled Fourier transform (`FFTMask`), the
discrete cosine and Haar wavelet transforms (`DCTOperator`, `HaarWavelet`),
Gaussian blur (`GaussianBlur`), 2-D and 3-D discrete gradients (`Gradient2D`,
`Gradient3D`), the row and column sums of optimal transport
(`MarginalOperator`), Kronecker and Sylvester products (`Kronecker`,
`Sylvester`), and multicommodity flow incidence (`MultiCommodityFlow`).
Operators are composed with `@`, `+`, and scalar multiplication.

## Proximal blocks

Each term passed to `ocs.minimize` applies one block function to an affine
expression `z = K x + b`. The table gives the metric class the block declares
(`scaling_class` in the code) and the most general metric its proximal
operator accepts when one is declared with
`compile(equilibrate="construct", metric_classes=...)` (see Scaling). The
default equilibration uses a diagonal metric for a block whose class is
diagonal or full, and a scalar metric for a scalar block.

| Term | Block function of `z` | Declared class | Most general metric |
|---|---|---|---|
| `equality(e)` | indicator of `z = 0` | diagonal | diagonal |
| `nonneg(e)` | indicator of `z >= 0` | diagonal | diagonal |
| `box(e, lo, hi)` | indicator of `lo <= z <= hi` | diagonal | diagonal |
| `l1(e, lam)` | `lam \|\|z\|\|_1` | diagonal | diagonal |
| `least_squares(e)` | `(1/2) \|\|z\|\|_2^2` | full | full |
| `l2(e, lam)` | `lam \|\|z\|\|_2` | scalar | full |
| `group_l2(e, lam, group_size)` | `lam sum_g \|\|z_g\|\|_2` | scalar | full, one shape shared by the groups |
| `pinball(e, tau)` | `sum_i max(tau z_i, (tau - 1) z_i)` | diagonal | diagonal |
| `logistic(e)` | `sum_i log(1 + exp(z_i))` | diagonal | diagonal |
| `pwl(e, ...)` | separable convex piecewise-linear | diagonal | diagonal |
| `soc(e)` | indicator of `\|\|w\|\|_2 <= s`, where `z = (s, w)` | scalar | `spatial_full` (one term) or `automorphism` |
| `psd(e, k)` | indicator of `z`, as a `k x k` matrix, being PSD | scalar | `automorphism` |
| `exp_cone(e)`, `pow_cone(e)` | exponential and power cones | scalar | scalar |

Each block is also a `ProxBlock` object, such as `ocs.NonNeg()`, whose method
`with_linear_quadratic(d, e)` returns the block
`f(z) + d^T z + (1/2) z^T diag(e) z`, with its proximal operator evaluated
from that of `f`. Exponential and power cone support is experimental.

## Accuracy

OCS has one default stopping test and two options. On the default path,
compiling a family and solving it with the residual test reach every
operator `K` only through its forward and adjoint products. No array of an
operator is read, and neither is its class or any fact it declares about
itself, apart from the program cache described below: the first identity term without an offset is the primal term and
every other term is a dual term, and the scaling is the stochastic
matrix-free equilibration, from products. The scaling options
`equilibrate="ras"` and `metric_classes={i: "spatial_full"}` estimate what
they need from random sign probes through the same products, and the
variants take their steps from power estimates of the operator norm.
`refine="auto"` and `equilibrate="construct"` use products only as well. The
refinement estimates its Jacobi preconditioner from random sign probes and
projects its Newton right side through a least-squares solve on products,
and the constructed metric is built from products on every family, also
when every operator declares itself well conditioned. The specialized
transport solver computes its starting potentials by conjugate gradients
through the marginal operator's products.

One mechanism looks at an operator object without entering the
arithmetic. The scaling's compiled program is cached, and for the shipped
operator classes the cache key records the operator's class and fields
(array identities, shapes, dtypes and scalar values, never array entries),
so that a program compiled for one operator is not reused after that
operator changes. An operator given only as functions skips the cache. The
iterates are the same either way.

The certified gap is evaluated under `accuracy="objective_gap"`, by
`certificate()`, `objective_bound()`, `validate()` and `report_text()`, by a
solve given an anchor that moves the point, and at every check of
`variant="pdhg_admm"`. Its rounding guard uses products only. When the
primal term is `NonNeg` or `L1`, the coupling of every dual witness is
decided in float32 and again on each operator's own adjoint, applied in
float64 to the same witness, whatever the operator's class. An operator
whose adjoint does not return float64 contributes its float32 product. Of
the dual routes, `"shift"` and `"ridge"` use products only (the ridge is a
`SumSquares` term through `ocs.Identity`, and its scale is read from the
block). Two parts of the certified gap use an operator's structure: the
`"packing"` route reads the resource matrix and the dimensions of `BinPack`,
and the no-DC imaging family's equality-projected witness uses the
operators' known structure, including a Fourier-symbol preconditioner.
Whether these routes and the ridge route apply is decided when the
certified gap is first evaluated, never by the compile and solve.

Other options that read more than products: `operator_norm="bound"` takes
its steps from a norm bound each operator declares about itself, and
`iteration_kernel=ocs.experimental.flow_step` applies the flow incidence
through its sparse nonzeros (a sparse product, the incidence is never
formed) and takes its ridge only as the identity term
`ocs.ir.Term(ocs.Identity(n), ocs.SumSquares().scaled(mu))`. The transport
interface's `accuracy="marginal_bracket"` rounds the plan onto the
transport polytope with row and column scalings, which uses the marginal
operator's known structure. The hybrid imaging variants
(`ocs.variants.ProductCGHybrid`) use the imaging operators' Fourier
structure. The validation harness `ocs.cvxpy_harness` forms the matrix. The
options differ otherwise only in
what they need from the block functions.

**Default: the residual test.** At the returned point `x` and dual `y`, one
proximal evaluation per block, at a step set by the point and the data, gives
an exact subgradient pair `(zbar, ybar)` with `ybar` in the subdifferential of
`f` at `zbar`. The point is accepted when the primal residual
`r_p = K x + b - zbar` and the dual residual `r_d = K^T ybar` satisfy

```
||r_p[i]||_2 <= tol * max(||K_i x||_2, ||b_i||_2)   for every block i,
||r_d||_2    <= tol * max_i ||K_i^T ybar_i||_2.
```

It needs only the operator products and the proximal operators of the
blocks. The test depends on the returned pair and the data alone, so two
algorithms that return the same pair get the same verdict, and it does not
change when the blocks and the objective are rescaled. It bounds the
residuals of the optimality conditions, not the objective error.

```python
compiled = family.compile(tol=1e-3)
sol = compiled.solve_instance(data)
```

**Option: the certified gap.** A dual feasible point `y` gives a lower bound
`D(y)` on the optimal value. The certified gap accepts `x` when its relative
primal infeasibility is at most `tol` and

```
|J(x) - D(y)| <= tol * max(|J(x)|, |D(y)|).
```

Select it when compiling, to stop on it, or evaluate it at a returned pair:

```python
compiled = family.compile(tol=1e-3, accuracy="objective_gap")
bound = compiled.objective_bound(sol.x, sol.y, data)
```

It needs, for every block, the value, the conjugate value, and the test for
membership in the conjugate's domain, in addition to the proximal operator.

**Option: an anchor.** Given a strictly feasible point with a finite
objective, a solve returns the mixture of the iterate and the anchor with the
smallest anchor weight that makes the objective finite, found by bisection,
and applies the residual test to that point. `sol.anchor_theta` is the
weight.

```python
sol = compiled.solve_instance(data, anchor=x_feasible)
```

It needs the values of the block functions in addition to their proximal
operators.

`sol.status` is one of `solved`, `inaccurate`, `unverified`,
`primal_infeasible`, `unbounded`, and `numerical_error`. The status `solved`
means the selected test passed at the returned point, and
`sol.accuracy_criterion` names it, `relative_residuals` or `objective_gap`.
The status `inaccurate` means the test failed or the iteration limit came
first, and `unverified` means the certified gap could not be decided, for
example because no dual feasible point was found. The default tolerance is
`tol=1e-3`, and the iterates are in single precision.

## Scaling

By default, OCS equilibrates with the stochastic matrix-free method of Diamond
and Boyd, from operator products alone. It uses a diagonal metric where a
block supports one, and a scalar metric otherwise. A richer metric is chosen
per term,

```python
compiled = family.compile(equilibrate="construct", metric_classes={0: "full"})
```

with classes `scalar`, `diagonal`, `full`, `spatial_full` (one second-order
cone term), and `automorphism` (second-order and semidefinite cones). The key
is the index of a dual term, counting the terms in order and skipping the term
applied to `x` itself. A full metric shared by the groups of a term pays when
the ill conditioning lies inside the groups, in the same rotation for every
group, the gain in conditioning exceeds the extra cost of an iteration, and the
operator is reused. It also pays on second-order cones of dimension 64 and
above. It is slower on a single solve, because the construction is part of
the first use.

## Interfaces

The native interface is the one above: operators, proximal blocks, and `ocs.minimize`.

### CVXPY

Importing `ocs.cvxpy_mf` registers the solve method `"OCS"` with CVXPY, through
CVXPY's public `Problem.register_solve`, so a problem written in CVXPY is solved
with OCS by `problem.solve(method="OCS")`.

```python
import cvxpy as cp
import numpy as np
import ocs.cvxpy_mf

x = cp.Variable(3)
prob = cp.Problem(cp.Minimize(cp.sum_squares(x - np.array([-1.0, 2.0, 3.0]))), [x >= 0])
prob.solve(method="OCS", tol=1e-3)
print(prob.status, x.value)   # optimal [0. 2. 3.]
```

CVXPY calls the method before it builds a solving chain. The method applies
CVXPY's own reductions up to cone lowering and passes the cone-lowered problem
to OCS, so CVXPY's matrix stuffing never runs and the constraint matrix is
never formed. Each constraint's expression tree becomes a forward and adjoint
product. No CVXPY file is modified.

The method writes back what `problem.solve()` writes back: the status, the
value, the values of the variables, the dual values of the constraints, and
`problem.solver_stats`. `problem.solution.attr` carries the OCS fields, such as
`ocs_status` and `ocs_accuracy_criterion`. Keywords other than `verbose` and
`warm_start` go to `compile`, for example `tol`, `accuracy`, and `max_blocks`.
The compiled family is kept with the problem, so a later solve with the same
keywords, after parameters change value, reuses it. A parameter that multiplies
the variable inside a constraint changes the operator, and such a problem is
compiled again on every solve with the current values of its parameters. For
many instances of one family, `ocs.cvxpy_mf.compile_mf` returns the compiled
family itself, for `solve_instance` and `solve_many`.

The method handles zero, nonnegative, second-order, semidefinite, exponential,
and power cones. It refuses the perspective atom on stock CVXPY, which
canonicalizes a perspective through an auxiliary stuffed problem.

`ocs.cvxpy_harness` does form the matrix, and is used only to check small
problems against a reference solver. Both CVXPY routes need the `validation`
extra, `pip install "ocsolver[validation]"`.
