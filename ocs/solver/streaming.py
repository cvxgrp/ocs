"""``family.compile(variant="streaming")``.

The streaming variant of this release is built for the Fourier/total-variation imaging model
(:class:`ocs.variants.StreamingImaging`): it keeps the dual and the product temporaries in host memory and passes them
through the device one slab of voxel planes at a time, which is how the billion-voxel problem is solved.  A general
family is not streamed by this release, and asking for it raises rather than falling back to another method.
"""
from __future__ import annotations


def compile_streaming(family, **kwargs):
    raise NotImplementedError(
        "variant='streaming' is available in this release for the Fourier/total-variation imaging model through "
        "ocs.variants.StreamingImaging(shape, idx, b, lam=..., tol=..., accuracy=...). A general family runs "
        "variant='pdhg' (the default), 'halpern' or 'pdhg_admm' with its data on the device.")
