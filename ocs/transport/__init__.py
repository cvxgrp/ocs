"""Prepared quadratic transport on NVIDIA GPUs.

This opt-in solver accepts by default on the relative residuals of criterion
e-stop-res (``accuracy="relative_residuals"``), computed from the returned
pair and the data as the general path defines them for this problem's
blocks (``ocs.transport._residuals.relative_residuals``). Its former
numerical feasibility/objective-bracket contract stays selectable as
``accuracy="marginal_bracket"``. It does not change ``ocs.CompiledFamily`` or
its stopping policy. CUDA imports are deferred until construction. Install
the ``transport`` extra first. The experimental streamed variant is
``ocs.transport._stream.StreamedQuadraticOT``.
"""
from ._prepared import PreparedQuadraticOT, QuadraticOTResult, OTConvergenceError

__all__ = ["PreparedQuadraticOT", "QuadraticOTResult", "OTConvergenceError"]
