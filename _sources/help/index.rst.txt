.. _help:

Help
====

Tests
-----

Run the tests from the cloned repository with

.. code-block:: bash

   python -m pytest tests

and check an installation with ``python -m ocs.doctor``, see :ref:`install`.

Bug reports
-----------

Please report issues via the
`GitHub issue tracker <https://github.com/cvxgrp/ocs/issues>`_, with

* the output of ``python -c "import ocs; print(ocs.__version__)"``,
* the fields ``status``, ``accuracy_criterion``, ``accuracy_detail``, and
  ``gap_history`` of the returned ``Solution``, and
* a small problem that shows the issue.
