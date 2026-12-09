<h1 align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/src/_static/ocs_wordmark_dark.svg">
  <img src="docs/src/_static/ocs_wordmark.svg" alt="OCS" width="450">
</picture>
</h1>

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Documentation](https://img.shields.io/badge/docs-online-brightgreen?logo=read-the-docs&style=flat)](https://www.cvxgrp.org/ocs/)

OCS (`operator-native convex solver`) is a numerical optimization package for
solving large-scale convex problems on GPUs, in which each linear operator is
given only as a function. The current version is `0.3.9`.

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

## Features

- Operators given as functions (`matvec` and `rmatvec`, or JAX-linear)
- On the default path no operator array, class or declared fact is read (opt-in exceptions are in
  [docs/guide.md](docs/guide.md#accuracy))
- Compile a family once, then solve many instances, alone or as a GPU batch
- Matrix-free equilibration, with richer per-term metrics on request
- Residual stopping test by default, certified objective gap as an option
- Variants: plain PDHG (default), Halpern, PDHG followed by ADMM, and streaming
- Fourier, wavelet, blur, gradient, transport, Kronecker, and flow operators
- Single precision on NVIDIA GPUs through JAX, small problems on a CPU
- Apache 2.0 licensed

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

`python -m ocs.doctor` prints the versions, the device JAX found, and the
result of a small solve on it, with a one-line verdict.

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
