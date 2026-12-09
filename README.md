<h1 align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/src/_static/ocs_logo_dark.svg">
  <img src="docs/src/_static/ocs_logo.svg" alt="OCS" width="450">
</picture>
</h1>

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Documentation](https://img.shields.io/badge/docs-online-brightgreen?logo=read-the-docs&style=flat)](https://www.cvxgrp.org/ocs/)

OCS (Operator-native Convex Solver) is a numerical optimization package for
solving large-scale convex problems on GPUs and CPUs without code changes.
Each linear operator is given only by its forward and adjoint map, which
enables efficient GPU parallelism at scale, speed, and batch high-throughput.
This software is quite preliminary, and the current version is `0.3.10`. We
will post a long paper describing the method.

OCS can also be called from [CVXPY](https://www.cvxpy.org/): after
`import ocs.cvxpy_mf`, `problem.solve(method="OCS")` solves a CVXPY problem
with OCS (see [Interfaces](#interfaces)).

The full documentation is available [here](https://www.cvxgrp.org/ocs/).

If you wish to cite OCS, see [here](https://www.cvxgrp.org/ocs/citing/).

## Overview

OCS solves problems of the form

```text
minimize    f_1(K_1 x + b_1) + ... + f_B(K_B x + b_B)
```

with variable `x in R^n`. Each `K_i` is a linear operator, which OCS reaches
only through the products `K_i x` and `K_i^T y` on its default path, so its
matrix is never formed. The few options that read more are listed in the guide.
Each `f_i` is a closed convex function from a library of proximal blocks, and
each `b_i` is a data vector. It uses the primal-dual hybrid gradient method
(PDHG) with a matrix-free equilibration.

**Supported blocks:** linear equalities and inequalities, boxes, second-order,
semidefinite, exponential, and power cones, the l1, l2, and group l2 norms,
least squares, the pinball and logistic losses, and separable piecewise-linear
functions.

## Access model

**Linear operator access.** For each block, OCS evaluates the products
`K_i x` and `K_i^T y` for vectors `x` and `y` of compatible sizes. On its
default path this is its only access to the operator, and it never forms the
entries, rows, or columns of `K_i`. The vectors `b_i` are given directly.

**Function access.** Each block function `f_i` is accessed only through its
proximal operator,

```text
prox_{f_i}(v; H) = argmin_u ( f_i(u) + (1/2) (u - v)^T H (u - v) )
```

where the vector `v` and the positive definite matrix `H`, called the metric,
are the arguments. There are three classes of functions, by the metrics `H` for
which the proximal operator can be evaluated:

- **Scalar:** `H = sigma I` for any `sigma > 0`.
- **Diagonal:** `H = diag(d)` for any vector `d` with positive entries.
- **Full:** any positive definite `H`.

The class of each `f_i` is part of its description, and the
[guide](docs/guide.md#proximal-blocks) lists the class of each block in the
library.

## Equilibration

Before solving, OCS scales the problem, replacing each `K_i` with
`D_i K_i E`. The matrix `E` is diagonal and common to all the blocks, and
`D_i` scales the rows of block `i`. The proximal operator of block `i` is then
evaluated in the metric `H_i = D_i^2`, so `D_i` is chosen in the class of
`f_i`.

1. **Scalar scaling.** `D_i` is a positive multiple of the identity. It scales
   all the rows of the block by the same factor.
2. **Diagonal scaling.** `D_i` is diagonal with positive entries. It scales
   each row of the block separately. This is traditional equilibration.
3. **Full scaling.** `D_i` is any positive definite matrix. It scales the block
   in any direction. It can remove ill conditioning inside a block that scalar
   and diagonal scaling cannot change, but each iteration then costs more. A
   block made of groups of the same size shares one small matrix among its
   groups.

By default OCS uses diagonal scaling where a block supports it, and scalar
scaling otherwise. A richer scaling, including full scaling, is chosen per
term when compiling (see [Scaling](docs/guide.md#scaling)). The OCS paper, in
preparation, will describe when each type is preferable.

## Installation

OCS requires Python 3.12 and JAX 0.11.1. On an NVIDIA GPU, run

```bash
pip install "jax[cuda12]==0.11.1"
pip install ocsolver
```

and import it as `ocs`. For small problems on a CPU, install `jax==0.11.1` in
place of `jax[cuda12]==0.11.1`. This release was tested on NVIDIA
A100-SXM4-80GB GPUs. To install from source and run the tests,

```bash
git clone https://github.com/cvxgrp/ocs.git
pip install ./ocs
cd ocs && python -m pytest tests
```

### OCS doctor

```bash
python -m ocs.doctor
```

The doctor checks an installation. It prints the OCS, Python, JAX, and jaxlib
versions, the device JAX will use (the GPU model and its memory, or CPU only),
the NVIDIA driver, the `OCS_DEVICE` setting, and the compile cache directory.
It then solves a three-variable nonnegative least-squares problem on that
device and ends with a one-line verdict, such as
`GPU found, smoke solve passed`. It exits with status 0 when the solve
passes and 1 otherwise, and `ocs.doctor()` returns the same report as a
dictionary. It changes nothing about how OCS solves. Run it

- right after installing, to confirm that OCS sees the GPU rather than
  running on the CPU,
- after changing JAX, CUDA, or the NVIDIA driver,
- when a solve fails or is much slower than expected, and
- before reporting a bug, with its report pasted into the issue.

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OCS_DEVICE` | `auto` | `gpu` or `cpu` (never overrides `JAX_PLATFORMS`) |
| `OCS_COMPILE_CACHE` | on | Persistent compilation cache (`0` turns it off) |
| `OCS_CACHE_DIR` | `~/.cache/ocs/jax_cache` | Cache directory |
| `OCS_COMPILE_CACHE_MIN_SECS` | `1` | Shortest compile time that is cached, in seconds |

## Interfaces

The native interface is Python (operators, proximal blocks, and
`ocs.minimize`), as in the [hello world](https://www.cvxgrp.org/ocs/examples/).
In [CVXPY](https://www.cvxpy.org/), `import ocs.cvxpy_mf` adds the solve method
`"OCS"`, and `problem.solve(method="OCS")` hands the problem to OCS before CVXPY
stuffs its constraint matrix, so that matrix is never formed and no CVXPY file
changes. `ocs.cvxpy_harness` checks small problems against a reference solver.
Both need `pip install "ocsolver[validation]"`.

## Project Structure

```text
ocs/              Public API: ocs.minimize, operators, blocks, use_device
  model/          Problem families, expressions, and compilation
  operators/      Linear operators, given by their products
  prox/           Proximal blocks, cones, and their metrics
  solver/         PDHG, equilibration, stopping tests, and certificates
  variants.py     PDHG followed by ADMM, streaming imaging, and the flow kernel
  transport/      Prepared quadratic optimal transport
  cvxpy_mf/       Matrix-free CVXPY interface
  cvxpy_harness/  Validation harness against a reference solver
  experimental/   Optional planner and experimental kernels
  doctor.py       Installation check (python -m ocs.doctor)
docs/             User guide (guide.md) and Sphinx documentation source (src/)
examples/         Example scripts, starting with hello_world.py
tests/            Test suite (pytest)
```

## License

Apache 2.0. See [LICENSE](LICENSE).
