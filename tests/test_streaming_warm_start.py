"""StreamingImaging.solve(x0=...): a supplied primal start for the streaming variant.

The instance is the imaging family's recipe at a small side (the fixed voxel
boxes, forty percent of the frequencies without DC, the unitary FFT), as the
release campaign's case scripts build it.  The measurement-derived start is
x0 = max(F^T b, 0), the adjoint of the sampled FFT applied to the data, clipped.
Asserted: both starts return a point that meets the residual test at the
tolerance, the supplied start is recorded, it takes no more updates than the
zero start on this instance, and a start of the wrong shape or with a
non-finite entry is refused before anything runs.
Run: python -m pytest tests/test_streaming_warm_start.py
"""
import numpy as np
import pytest

from ocs.solver.imaging_streamed import StreamingImaging

L = 48
TOL = 1e-3


def _instance(L):
    n = L ** 3
    idx = np.sort(np.random.default_rng(0).choice(n, int(.4 * n), replace=False))
    idx = idx[idx != 0]
    phantom = np.zeros((L, L, L), np.float32)
    phantom[8:28, 10:34, 12:30] = 1
    phantom[20:36, 6:20, 18:38] += .5
    z = np.fft.fft(phantom.reshape(-1).astype(np.float64), norm="ortho")[idx]
    b = np.r_[z.real, z.imag].astype(np.float32)
    k = idx.size
    sp = np.zeros(n, np.complex128)
    sp[idx] = b[:k].astype(np.float64) + 1j * b[k:].astype(np.float64)
    x0 = np.maximum(np.fft.ifft(sp, norm="ortho").real, 0).astype(np.float32)
    return idx, b, x0


@pytest.fixture(scope="module")
def instance():
    return _instance(L)


def _solve(instance, x0=None, max_updates=25500):
    idx, b, _ = instance
    f = StreamingImaging((L,) * 3, idx, b, primal_weight=1.0, accuracy="relative_residuals", tol=TOL)
    sol = f.solve(max_updates=max_updates, seconds=600, x0=x0)
    return f, sol


def _residuals(sol):
    # The streaming executor returns an ImagingReturn; the residual test's e_p and e_d live in its assessment.
    a = sol.assessment
    return float(a["relative_primal_residual"]), float(a["relative_dual_residual"])


def test_zero_start_meets_the_residual_test(instance):
    f, sol = _solve(instance)
    assert f.start == "zero"
    assert sol.status == "solved", (sol.status, sol.termination, _residuals(sol))
    assert max(_residuals(sol)) <= TOL


def test_supplied_start_meets_the_residual_test_and_is_recorded(instance):
    idx, b, x0 = instance
    f, sol = _solve(instance, x0=x0)
    assert f.start == "supplied"
    assert sol.status == "solved", (sol.status, sol.termination, _residuals(sol))
    assert max(_residuals(sol)) <= TOL
    assert np.all(np.isfinite(np.asarray(sol.x)))


def test_supplied_start_takes_no_more_updates_than_zero(instance):
    _, zero = _solve(instance)
    _, warm = _solve(instance, x0=instance[2])
    assert warm.iters <= zero.iters, (warm.iters, zero.iters)


def test_supplied_start_accepts_float64_and_casts(instance):
    idx, b, x0 = instance
    f, sol = _solve(instance, x0=x0.astype(np.float64))
    assert f.start == "supplied" and sol.status == "solved"


@pytest.mark.parametrize("bad", ["shape", "nan", "dtype"])
def test_bad_start_is_refused_before_running(instance, bad):
    idx, b, x0 = instance
    f = StreamingImaging((L,) * 3, idx, b, primal_weight=1.0, accuracy="relative_residuals", tol=TOL)
    if bad == "shape":
        x = x0[:-1]
    elif bad == "nan":
        x = x0.copy(); x[3] = np.nan
    else:
        x = x0.astype(np.complex64)
    with pytest.raises(ValueError):
        f.solve(max_updates=100, seconds=60, x0=x)
    # the invocation was not consumed, so a valid call still runs
    sol = f.solve(max_updates=25500, seconds=600, x0=x0)
    assert sol.status == "solved"
