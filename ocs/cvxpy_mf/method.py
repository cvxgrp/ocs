"""OCS behind CVXPY's own front end, with no change to CVXPY.

Importing ``ocs.cvxpy_mf`` registers the solve method ``"OCS"`` through
CVXPY's public hook ``cvxpy.Problem.register_solve``, so that a problem
written in CVXPY is solved with

    problem.solve(method="OCS")

CVXPY calls a registered method in place of its own ``Problem._solve``,
before it builds a solving chain.  The method runs CVXPY's own reductions
up to cone lowering (``solve._cone_lower``) and hands the cone-lowered
problem to OCS (``solve.stuff_mf``), so ``ConeMatrixStuffing`` never runs
and the constraint matrix is never formed.  Each constraint's LinOp tree
becomes a forward and adjoint closure, the operator OCS uses.  No file of
CVXPY is modified and nothing in CVXPY is replaced at run time.

Keywords other than ``verbose``, ``warm_start`` and ``solver`` go to
``ProblemFamily.compile``, for example ``tol``, ``accuracy`` or
``max_blocks``.  The compiled family is kept on the problem: a later solve
of the same problem with the same keywords, after parameters change value,
reuses it, as CVXPY reuses its canonicalization for a DPP problem.  A
parameter that multiplies the variable inside a constraint changes the
operator, so such a problem is cone-lowered and compiled again on every
solve with the parameters' current values.
"""
from __future__ import annotations

import time
import warnings

import numpy as np

METHOD = "OCS"

# Keyword values that identify a compiled family exactly.  A family
# compiled with any other kind of value (an array, a callable) is not kept.
_KEY_TYPES = (bool, int, float, str, type(None))


def register(name: str = METHOD) -> None:
    """Register the solve method ``name`` (default ``"OCS"``) with CVXPY,
    through ``cvxpy.Problem.register_solve``.  Importing ``ocs.cvxpy_mf``
    calls this once when CVXPY is installed."""
    import cvxpy as cp
    cp.Problem.register_solve(name, solve_method)


def _cache_key(kwargs):
    if not all(isinstance(v, _KEY_TYPES) for v in kwargs.values()):
        return None
    return tuple(sorted(((k, type(v).__name__, v) for k, v in kwargs.items()),
                        key=lambda item: item[0]))


def _param_data(params):
    data = {}
    for p in params:
        if p.value is None:
            raise ValueError(f"parameter '{p.name()}' has no value")
        data[p.name() or f"param{p.id}"] = p.value
    return data


def _unconstrained_solution(prob, error):
    """The cone-lowered problem has no constraints, so its objective is
    linear over all of R^n: unbounded unless the cost is zero, and then
    every point is optimal and zero is returned.  The optimal value is set
    from the objective after the point is written back (see solve_method)."""
    import cvxpy.settings as s
    from cvxpy.reductions.solution import Solution, failure_solution

    cost = np.asarray(error.cost_fn(_param_data(prob.parameters())), np.float64)
    if np.any(cost != 0):
        return failure_solution(s.UNBOUNDED, {})
    primal = {v.id: np.zeros(v.shape) for v in prob.variables()}
    return Solution(s.OPTIMAL, np.nan, primal, {}, {})


def solve_method(problem, *args, verbose: bool = False,
                 warm_start: bool = False, solver=None, **kwargs):
    """Solve the CVXPY ``problem`` with OCS, without forming its constraint
    matrix, and write the result back as ``problem.solve()`` does.

    Called by CVXPY as ``problem.solve(method="OCS", **kwargs)``.  Returns
    the optimal value and sets ``problem.status``, ``problem.value``, the
    variables' values, the constraints' dual values, ``problem.solution``
    (whose ``attr`` carries the OCS fields such as ``ocs_status`` and
    ``ocs_accuracy_criterion``) and ``problem.solver_stats``.  ``warm_start``
    is accepted for compatibility and has no effect.  ``solver`` may only be
    ``None`` or ``"OCS"``.
    """
    import cvxpy.settings as s
    from cvxpy import error
    from cvxpy.problems.problem import SolverStats
    from .solve import UnconstrainedProblem, _cone_lower, stuff_mf

    if args:
        raise TypeError("problem.solve(method='OCS') takes keyword arguments only")
    if solver not in (None, METHOD):
        raise ValueError(f"method='OCS' solves with OCS and cannot be combined "
                         f"with solver={solver!r}")
    del warm_start

    key = _cache_key(kwargs)
    cache = problem.__dict__.setdefault("_ocs_method_cache", {})
    entry = cache.get(key) if key is not None else None
    t_start = time.perf_counter()
    if entry is None:
        try:
            prob, stack = _cone_lower(problem, operator_params="evaluate")
        except NotImplementedError as exc:
            raise error.SolverError(f"OCS cannot solve this problem: {exc}") from exc
        evaluated = any(type(red).__name__ == "EvalParams" for red, _ in stack)
        try:
            stuffed = stuff_mf(prob, **kwargs)
        except UnconstrainedProblem as exc:
            stuffed, cvx_sol = None, _unconstrained_solution(prob, exc)
        except NotImplementedError as exc:
            raise error.SolverError(f"OCS cannot solve this problem: {exc}") from exc
        # Keep the family only if every parameter is still data: none was
        # frozen into the operator (EvalParams), so new values need no compile.
        if stuffed is not None and key is not None and not evaluated:
            cache.clear()
            cache[key] = (stuffed, stack)
    else:
        stuffed, stack = entry
        evaluated = False
    t_setup = time.perf_counter() - t_start

    t_solve = 0.0
    if stuffed is not None:
        data = stuffed.param_data()
        t0 = time.perf_counter()
        sol = stuffed.compiled.solve_instance(data)
        t_solve = time.perf_counter() - t0
        cvx_sol = stuffed.solution(sol, data)
        if cvx_sol.attr is not None:
            cvx_sol.attr[s.EXTRA_STATS] = sol
    if cvx_sol.attr is None:
        cvx_sol.attr = {}
    cvx_sol.attr["ocs_operator_parameters_evaluated"] = evaluated
    cvx_sol.attr[s.SETUP_TIME] = t_setup
    cvx_sol.attr[s.SOLVE_TIME] = t_solve
    for red, inv in reversed(stack):
        cvx_sol = red.invert(cvx_sol, inv)

    # The same checks CVXPY's own Problem.unpack_results makes.
    if cvx_sol.status in s.INACCURATE:
        warnings.warn("Solution may be inaccurate. Try a tighter tol, or solve "
                      "with verbose=True for more information.")
    if cvx_sol.status in s.ERROR:
        raise error.SolverError("Solver 'OCS' failed.")
    problem.unpack(cvx_sol)
    if stuffed is None and cvx_sol.status in s.SOLUTION_PRESENT:
        problem._solution.opt_val = problem.value
    problem._solver_stats = SolverStats.from_dict(cvx_sol.attr or {}, METHOD)
    problem._compilation_time = t_setup
    if verbose:
        attr = cvx_sol.attr or {}
        print(f"OCS: status {problem.status}, value {problem.value}, "
              f"iterations {attr.get(s.NUM_ITERS)}, criterion "
              f"{attr.get('ocs_accuracy_criterion')}, setup {t_setup:.3g} s, "
              f"solve {t_solve:.3g} s")
    return problem.value
