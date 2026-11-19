"""CappedSimplex, LogUtility and PowerUtility against float64 references."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from ocs.prox.library import CappedSimplex, LogUtility, PowerUtility
from ocs.prox.groups import build_groups, grouped_moreau_dual


def _weighted_projection64(v, t, cap):
    """argmin sum (u - v)^2 / (2 t) s.t. u >= 0, sum u <= cap, by bisection on mu."""
    v, t = np.asarray(v, np.float64), np.asarray(t, np.float64)
    if np.maximum(v, 0).sum() <= cap:
        return np.maximum(v, 0)
    lo, hi = 0.0, float(np.max(v / t))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.maximum(v - mid * t, 0).sum() > cap:
            lo = mid
        else:
            hi = mid
    return np.maximum(v - hi * t, 0)


@pytest.mark.parametrize("group", [1, 7, 300])
@pytest.mark.parametrize("diagonal", [False, True])
def test_capped_simplex_projection(group, diagonal):
    rng = np.random.default_rng(group + 10 * diagonal)
    groups = 40
    caps = rng.uniform(0.0, 3.0, groups).astype(np.float32)
    caps[0] = 0.0
    v = rng.normal(size=groups * group).astype(np.float32) * 2
    v[group:2 * group] = -np.abs(v[group:2 * group])          # a group already inside
    t = (rng.uniform(0.2, 5.0, v.size).astype(np.float32) if diagonal
         else np.float32(0.7))
    block = CappedSimplex(caps, group)
    u = np.asarray(jax.jit(block.prox)(jnp.asarray(v), jnp.asarray(t)), np.float64)
    assert np.all(u >= 0)
    rows = u.reshape(groups, group)
    assert np.all(rows.sum(1) <= caps.astype(np.float64) * (1 + 1e-6) + 1e-30)
    tt = np.broadcast_to(np.asarray(t, np.float64), v.shape).reshape(groups, group)
    for g in range(groups):
        ref = _weighted_projection64(v.reshape(groups, group)[g], tt[g], float(caps[g]))
        assert np.allclose(rows[g], ref, atol=2e-5 * (1 + np.abs(ref).max()))


def test_capped_simplex_conjugate_is_support_function():
    rng = np.random.default_rng(3)
    caps = np.array([0.0, 1.5, 2.0, 0.3], np.float32)
    block = CappedSimplex(caps, 5)
    for _ in range(20):
        y = rng.normal(size=20).astype(np.float32)
        rows = y.reshape(4, 5).astype(np.float64)
        # Extreme points of {u >= 0, sum u <= c}: 0 and c e_i.
        ref = sum(max(0.0, c * rows[g].max()) for g, c in enumerate(caps.astype(np.float64)))
        assert np.isclose(float(block.conj_value(jnp.asarray(y))), ref, rtol=1e-6, atol=1e-6)
        assert bool(block.conj_in_domain(jnp.asarray(y)))


def test_capped_simplex_value():
    block = CappedSimplex(np.array([1.0, 2.0], np.float32), 3)
    assert float(block.value(jnp.array([0.2, 0.3, 0.5, 1.0, 0.5, 0.5]))) == 0.0
    assert float(block.value(jnp.array([0.2, 0.3, 0.6, 1.0, 0.5, 0.5]))) == np.inf
    assert float(block.value(jnp.array([0.2, -0.3, 0.5, 1.0, 0.5, 0.5]))) == np.inf


def _scalar_root64(f, lo, hi):
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_log_utility_proxes():
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(size=200) * 10, [1e4, -1e4, 0.0, 1e-30, 3e3]]).astype(np.float32)
    w = rng.uniform(0.3, 3.0, v.size).astype(np.float32)
    t = rng.uniform(1e-4, 10.0, v.size).astype(np.float32)
    block = LogUtility(w)
    u = np.asarray(block.prox(jnp.asarray(v), jnp.asarray(t)), np.float64)
    y = np.asarray(block.conj_prox(jnp.asarray(v), jnp.asarray(t)), np.float64)
    v64, w64, t64 = (a.astype(np.float64) for a in (v, w, t))
    u_ref = (v64 + np.sqrt(v64 ** 2 + 4 * t64 * w64)) / 2
    y_ref = (v64 - np.sqrt(v64 ** 2 + 4 * t64 * w64)) / 2
    assert np.all(u > 0) and np.all(y < 0)
    assert np.allclose(u, u_ref, rtol=2e-6)
    assert np.allclose(y, y_ref, rtol=2e-6)
    # The conjugate prox is the Moreau complement: v = t prox_{f/t}(v/t) + prox_{t f*}(v).
    shifted = np.asarray(block.prox(jnp.asarray(v / t), jnp.asarray(1 / t)), np.float64)
    assert np.allclose(t64 * shifted + y, v64, rtol=1e-5, atol=1e-4)


def test_log_utility_conjugate():
    w = np.array([0.5, 2.0, 1.3], np.float32)
    block = LogUtility(w)
    y = np.array([-0.7, -3.0, -0.01], np.float32)
    # f^*(y) = sup_z y z + w log z, attained at z = -w / y.
    z = -w.astype(np.float64) / y.astype(np.float64)
    ref = float(np.sum(y * z + w * np.log(z)))
    assert np.isclose(float(block.conj_value(jnp.asarray(y))), ref, rtol=1e-6)
    assert bool(block.conj_in_domain(jnp.asarray(y)))
    assert not bool(block.conj_in_domain(jnp.asarray([-1.0, 0.0, -1.0])))
    assert float(block.conj_value(jnp.asarray([-1.0, 0.0, -1.0]))) == np.inf
    assert float(block.value(jnp.asarray([1.0, 2.0, 0.0]))) == np.inf


@pytest.mark.parametrize("gamma", [0.25, 0.5, 0.8])
def test_power_utility_proxes(gamma):
    rng = np.random.default_rng(int(gamma * 100))
    v = np.concatenate([rng.normal(size=60) * 5, [200.0, -200.0, 0.0]]).astype(np.float32)
    w = rng.uniform(0.3, 3.0, v.size).astype(np.float32)
    t = rng.uniform(1e-2, 5.0, v.size).astype(np.float32)
    block = PowerUtility(w, gamma)
    u = np.asarray(block.prox(jnp.asarray(v), jnp.asarray(t)), np.float64)
    y = np.asarray(block.conj_prox(jnp.asarray(v), jnp.asarray(t)), np.float64)
    assert np.all(u > 0) and np.all(y < 0)
    p = 1 / (1 - gamma)
    for i in range(v.size):
        vi, wi, ti = float(v[i]), float(w[i]), float(t[i])
        a = ti * wi * gamma
        u_ref = _scalar_root64(lambda s: s - vi - a * s ** (gamma - 1), 0.0, max(vi, 0) + 1 + a)
        b = ti * (wi * gamma) ** p
        q_ref = _scalar_root64(lambda s: s + vi - b * s ** (-p), 0.0, max(-vi, 0) + 1 + b)
        assert np.isclose(u[i], u_ref, rtol=1e-4, atol=1e-6)
        assert np.isclose(-y[i], q_ref, rtol=1e-4, atol=1e-6)


def test_power_utility_conjugate():
    gamma = 0.5
    w = np.array([0.5, 2.0], np.float32)
    block = PowerUtility(w, gamma)
    y = np.array([-0.4, -3.0], np.float32)
    z = (w.astype(np.float64) * gamma / -y.astype(np.float64)) ** (1 / (1 - gamma))
    ref = float(np.sum(y * z + w * z ** gamma))
    assert np.isclose(float(block.conj_value(jnp.asarray(y))), ref, rtol=1e-5)


def test_grouped_dual_uses_conjugate_prox():
    w = np.array([1.0, 2.0, 0.5, 1.5], np.float32)
    blocks = [LogUtility(w[:2]), LogUtility(w[2:])]
    groups = build_groups(blocks, [(0, 2), (2, 4)])
    dual = grouped_moreau_dual(groups, 4)
    v = jnp.asarray([1e4, -3.0, 5e3, 0.2], jnp.float32)
    s = jnp.asarray([1e-3, 1.0, 2e-3, 0.5], jnp.float32)
    y = np.asarray(dual(v, s), np.float64)
    v64, s64 = np.asarray(v, np.float64), np.asarray(s, np.float64)
    ref = (v64 - np.sqrt(v64 ** 2 + 4 * s64 * w)) / 2
    assert np.all(y < 0)
    assert np.allclose(y, ref, rtol=2e-6)
