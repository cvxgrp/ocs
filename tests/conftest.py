"""Shared fixtures.

The only things here are the pins that name which acceptance criterion a
legacy test file is making its assertions about: one for compiled families,
one for the transport interface.
"""
import pytest

import ocs.model.compile as _compile_module


@pytest.fixture(autouse=True)
def certified_gap_default(monkeypatch, request):
    """Pin the certified gap for the files written against it.

    Since 0.3.9 the default criterion is ``"relative_residuals"``.  The legacy
    files make their assertions about the certified gap, which was the
    default when they were written, so they compile with it unless a call
    names another criterion.  ``test_relative_residuals.py``,
    ``test_stopping_scale.py``, ``test_variants.py``, ``test_cvxpy_method.py``, and
    ``test_default_operator_only.py`` test the new default
    and are not pinned.
    ``residual_criterion`` below wraps this pin, so files marked with it still
    compile with ``"residual"``.
    """
    if request.module.__name__.endswith(("test_relative_residuals", "test_stopping_scale", "test_variants",
                                         "test_cvxpy_method", "test_default_operator_only")):
        return None
    original = _compile_module.compile_family

    def pinned(family, **kwargs):
        kwargs.setdefault("accuracy", "objective_gap")
        return original(family, **kwargs)

    monkeypatch.setattr(_compile_module, "compile_family", pinned)
    return pinned


# Files that test the transport's new default; every other file is pinned.
_TRANSPORT_DEFAULT_FILES = ("test_transport_relative_residuals",)


@pytest.fixture(autouse=True)
def marginal_bracket_transport_default(monkeypatch, request):
    """Pin the transport interface's former test for the files written against it.

    Since 0.3.9 ``PreparedQuadraticOT`` (and the streamed variant) accept on
    ``"relative_residuals"`` by default.  The legacy transport files assert the
    marginal, nonnegativity and objective-bracket gate (``gate_pass``,
    ``upper``, ``lower``), so sessions they construct use
    ``"marginal_bracket"`` unless a call names another criterion.
    """
    if request.module.__name__.rsplit(".", 1)[-1] in _TRANSPORT_DEFAULT_FILES:
        return None
    from ocs.transport import _prepared as _transport_module
    monkeypatch.setattr(_transport_module, "DEFAULT_ACCURACY", "marginal_bracket")
    return "marginal_bracket"


@pytest.fixture
def residual_criterion(monkeypatch):
    """Compile with the RESIDUAL acceptance criterion for the marked file.

    Before 0.3.9 OCS accepted on a CERTIFIED OBJECTIVE GAP by default, and
    the files pinned above still do (since 0.3.9 the default is the relative
    residual test, ``"relative_residuals"``): ``status == "solved"`` there
    means a strict lower bound on the optimal value was established at the
    returned point and the gap to the objective value there met ``tol``.  The
    relative prox-graph residual is still computed and still reported, but it
    no longer awards the status, because it is a property of the algorithm's
    splitting rather than of the point's objective accuracy.

    A file marked with this fixture is making assertions ABOUT THAT RESIDUAL,
    or about something measured through it:

      * the residual and relative-scaling machinery itself;
      * equivalence between code paths (dense against compact, batched against
        single, dual layouts, PDHG variants), where the claim is that two
        routes produce the SAME point and the same reported number;
      * the effect of an algorithm knob, such as the primal weight;
      * cone KKT acceptance, for families whose blocks declare no exact
        conjugate-domain contract and therefore cannot certify an objective
        bound at all.

    None of those are objective-accuracy claims, and none of their assertions
    are weakened by this fixture: it names the criterion they were written
    for.  The default criterion has its own tests, in
    ``tests/test_batch_result_contract.py``.

    Grep for ``residual_criterion`` to see exactly which files are pinned.
    """
    original = _compile_module.compile_family

    def pinned(family, **kwargs):
        kwargs.setdefault("accuracy", "residual")
        return original(family, **kwargs)

    monkeypatch.setattr(_compile_module, "compile_family", pinned)
    return pinned
