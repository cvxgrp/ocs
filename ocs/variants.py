"""The variants of the method (the paper's section "Variants"), for the user to select.

The method is plain PDHG with matrix-free equilibration, and the residual test is the default stopping test
(``accuracy="relative_residuals"``; the certified gap is ``accuracy="objective_gap"``).  The variants:

* ``family.compile(variant="halpern")``   PDHG with Halpern steps and restarts (``pdhg_variant="halpern"``).
* ``family.compile(variant="pdhg_admm")`` PDHG followed by ADMM, for any family: the least-squares terms stay in an
                                          x-update solved by conjugate gradients, every other term is split
                                          (:class:`PDHGADMMFamily`).
* :class:`StreamingImaging`               the streaming variant, for the Fourier/total-variation imaging model: the
                                          dual and the product temporaries stay in host memory and pass through the
                                          device one slab at a time, with the iterates of PDHG at constant scalar
                                          steps.  ``family.compile(variant="streaming")`` on any other family raises.
* :class:`ProductCGHybrid`                PDHG followed by ADMM for the same imaging model at the billion-voxel scale.
                                          STRUCTURE-USING: its x-update fixes the model's known constant null
                                          direction (a rank-one mean term), so it is not covered by the
                                          operator-only statement below.
* :class:`FlowKernel`                     the weighted-log multicommodity flow with the primal pass of each iteration
                                          fused into one GPU kernel (Pallas/Triton): plain PDHG steps, the primal
                                          weight updated for 20 blocks and then held, the flow resident on the device.
* :class:`StreamedFlow`                   the same iteration with the flow in arc blocks, which may live in host memory.

Every variant except :class:`ProductCGHybrid` accesses each operator only through its products, and every
variant accepts a point only by the stopping test.  The steps and the residual scales come from power estimates
of the operator norms from products (``equilibrate.STEP_NORM_ITERS`` steps for the steps, 20 for the residual
scales), never from an analytic bound (Miria, 2026-12-08).
"""
from .solver.pdhg_admm import PDHGADMMFamily, compile_pdhg_admm

__all__ = ["PDHGADMMFamily", "compile_pdhg_admm", "StreamingImaging", "ImagingReturn", "ProductCGHybrid",
           "FlowKernel", "StreamedFlow", "flow_operator_norm"]


def __getattr__(name):
    # the imaging and flow variants are imported on first use, so ``import ocs.variants`` stays light
    if name in ("StreamingImaging", "ImagingReturn"):
        from .solver import imaging_streamed
        return getattr(imaging_streamed, name)
    if name in ("ProductCGHybrid", "OperatorOnlyHybrid"):
        if name == "OperatorOnlyHybrid":
            # the name before 2026-12-08, kept as an alias: the class is structure-using
            import warnings
            warnings.warn("ocs.variants.OperatorOnlyHybrid is now ocs.variants.ProductCGHybrid "
                          "(it uses the imaging operators' structure, so it is not operator only)",
                          DeprecationWarning, stacklevel=2)
        from .solver.imaging_hybrid_productcg import ProductCGHybrid
        return ProductCGHybrid
    if name == "FlowKernel":
        from .solver.flow_kernel import FusedFlow
        return FusedFlow
    if name == "StreamedFlow":
        from .solver.flow_stream import StreamedFlow
        return StreamedFlow
    if name == "flow_operator_norm":
        from .solver.flow_stream import power_norm_chunked
        return power_norm_chunked
    raise AttributeError(f"module 'ocs.variants' has no attribute {name!r}")
