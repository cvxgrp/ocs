"""compile(adaptive_omega=True, adaptive_blocks=N): the primal weight adapts
during the first N blocks and is then held (opt-in, 0.3.9).

The freeze changes the metric of the tail only; the stopping test and what it
accepts are unchanged, so every solve here is judged by the same residual test.
"""
import numpy as np
import pytest


def _family():
    import jax.numpy as jnp
    import ocs
    rng = np.random.default_rng(0)
    A = jnp.asarray(rng.standard_normal((40, 25)), jnp.float32)
    K = ocs.LinearOperator.from_forward(lambda v: A @ v, n=25, m=40)
    x = ocs.Variable(25)
    b = ocs.Parameter("b")
    fam = ocs.minimize([ocs.nonneg(x), ocs.least_squares(K @ x - b)])
    data = {"b": jnp.asarray(rng.standard_normal(40), jnp.float32)}
    return fam, data


def _compile(fam, **kw):
    kw = {"tol": 1e-4, "block": 10, "max_blocks": 2000, "equilibrate": "scalar",
          "adaptive_omega": True, "accuracy": "relative_residuals", **kw}
    return fam.compile(**kw)


@pytest.mark.parametrize("bad", [0, -3, 2.5, True])
def test_adaptive_blocks_must_be_a_positive_integer(bad):
    fam, _ = _family()
    with pytest.raises(ValueError, match="positive integer"):
        _compile(fam, adaptive_blocks=bad)


def test_adaptive_blocks_requires_the_weight_update():
    fam, _ = _family()
    with pytest.raises(ValueError, match="adaptive_omega=True"):
        _compile(fam, adaptive_omega=False, adaptive_blocks=5)


def test_adaptive_blocks_requires_the_residual_test():
    fam, _ = _family()
    with pytest.raises(ValueError, match="relative_residuals"):
        _compile(fam, adaptive_blocks=5, accuracy="objective_gap")


def test_a_freeze_after_the_last_block_changes_nothing():
    fam, data = _family()
    free = _compile(fam).solve_instance(data)
    late = _compile(fam, adaptive_blocks=10 ** 6).solve_instance(data)
    assert free.status == late.status == "solved"
    assert free.iters == late.iters
    np.testing.assert_allclose(np.asarray(late.x), np.asarray(free.x), rtol=1e-5, atol=1e-6)


def test_an_early_freeze_still_meets_the_same_test():
    fam, data = _family()
    comp = _compile(fam, adaptive_blocks=2)
    assert comp.meta["adaptive_blocks"] == 2
    s = comp.solve_instance(data)
    assert s.status == "solved" and s.residual <= 1e-4
