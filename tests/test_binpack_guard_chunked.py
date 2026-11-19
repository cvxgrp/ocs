"""The chunked f64 rounding guard of a bin-packing family gives the same
assessment as the unchunked one."""
import numpy as np
import jax.numpy as jnp

import ocs
import ocs.model.compile as C


def _family(I=60, B=7, R=2, seed=0):
    rng = np.random.default_rng(seed)
    Rmat = rng.uniform(0.5, 2.0, (R, I)).astype(np.float32)
    caps = rng.uniform(5.0, 10.0, (R, B)).astype(np.float32)
    x = ocs.Variable(I * B)
    K = ocs.BinPack(Rmat, B)
    prob = ocs.minimize([ocs.nonneg(x), ocs.nonneg(ocs.Weighted(K, -1.) @ x + ocs.Parameter("rhs"))],
                        cost=ocs.Parameter("c"))
    rhs = jnp.asarray(np.concatenate([np.ones(I, "f"), caps.ravel()]))
    cost = jnp.asarray(-np.repeat(rng.uniform(1, 8, I).astype("f"), B))
    return prob, {"rhs": rhs, "c": cost}


def test_chunked_guard_matches_unchunked(monkeypatch):
    prob, data = _family()
    reference = prob.compile(tol=1e-3, max_blocks=400, primal_weight=10.0)
    s = reference.solve_instance(data)
    packet = reference.objective_bound(s.x, s.y, data, recover=False)
    monkeypatch.setattr(C, "_BINPACK_GUARD_CHUNK_ENTRIES", 16)
    prob2, _ = _family()
    chunked = prob2.compile(tol=1e-3, max_blocks=400, primal_weight=10.0)
    packet2 = chunked.objective_bound(s.x, s.y, data, recover=False)
    for key in ("objective_lower_bound", "objective_lower_bound_available", "objective_primal_value"):
        assert np.array_equal(np.asarray(packet[key]), np.asarray(packet2[key])), key
    assert reference.acceptance(packet)["target_met"] == chunked.acceptance(packet2)["target_met"]
    s2 = chunked.solve_instance(data)
    assert s2.status == s.status and s2.iters == s.iters
