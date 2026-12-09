.. _install:

Install
=======

OCS requires Python 3.12 and JAX 0.11.1.

On an NVIDIA GPU
----------------

.. code-block:: bash

   pip install "jax[cuda12]==0.11.1"
   pip install ocsolver

and import it as ``ocs``.
This release was tested on NVIDIA A100-SXM4-80GB GPUs.

On a CPU
--------

For small problems on a CPU, install ``jax==0.11.1`` in place of
``jax[cuda12]==0.11.1``.

From source
-----------

.. code-block:: bash

   git clone https://github.com/cvxgrp/ocs.git
   pip install ./ocs

The CVXPY interfaces need the ``validation`` extra,
``pip install "ocsolver[validation]"``, and the prepared quadratic transport
solver needs the ``transport`` extra, see :doc:`/quadratic_transport`.

Verifying the installation
--------------------------

.. code-block:: bash

   python -m ocs.doctor

prints the versions, the device JAX found, and the result of a small solve on
it, with a one-line verdict.

Environment variables
---------------------

OCS reads these variables once, when it is imported.
``ocs.use_device("cpu")`` does the same as ``OCS_DEVICE=cpu`` from Python,
before the first array is created.

.. list-table::
   :widths: 30 20 50
   :header-rows: 1

   * - Variable
     - Default
     - Description
   * - ``OCS_DEVICE``
     - ``auto``
     - ``auto`` keeps the device JAX finds, ``gpu`` asks for CUDA, and
       ``cpu`` hides the GPU. An explicit ``JAX_PLATFORMS`` is never
       overridden.
   * - ``OCS_COMPILE_CACHE``
     - on
     - JAX's persistent compilation cache, so a second process with the same
       program shapes skips the compile. ``0`` turns it off.
   * - ``OCS_CACHE_DIR``
     - ``~/.cache/ocs/jax_cache``
     - Where the compilation cache is kept (under ``$XDG_CACHE_HOME`` when
       that is set).
   * - ``OCS_COMPILE_CACHE_MIN_SECS``
     - ``1``
     - Shortest compile time, in seconds, of a program that is cached.

The cache stores compiled programs, never numbers, so a solve is the same
with it or without it.
