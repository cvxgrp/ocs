"""Matrix-free CVXPY bridge: canonicalize with CVXPY, solve with OCS,
never form the constraint matrix.

The seam is CVXPY's LinOp tree (built before matrix stuffing); see
``linop_walker`` for the operator emission.

Importing this package registers the solve method ``"OCS"`` with CVXPY
(``cvxpy.Problem.register_solve``), so ``problem.solve(method="OCS")``
solves a CVXPY problem this way (see ``method``).  No CVXPY file is changed.
"""
from .linop_walker import LinOpWalker, make_affine_forward, make_affine_operator

__all__ = ["LinOpWalker", "make_affine_forward", "make_affine_operator",
           "solve_mf", "compile_mf", "register", "solve_method"]


def __getattr__(name):
    # solve/compile import cvxpy reduction machinery; load lazily so the
    # walker stays importable without cvxpy installed.
    if name in ("solve_mf", "compile_mf"):
        from . import solve as _solve
        return getattr(_solve, name)
    raise AttributeError(name)


from .method import register, solve_method  # noqa: E402

try:
    import cvxpy as _cvxpy  # noqa: F401
except ImportError:          # the walker works without CVXPY
    pass
else:
    register()
