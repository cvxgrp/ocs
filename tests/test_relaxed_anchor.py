"""Relaxed PDHG, the carried primal weight, the primal anchor, best-primal
retention and operator norm bounds, on a small weighted-log flow problem
checked against CVXPY with Clarabel."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

import ocs


def _network():
    # A directed ring with chords on 6 nodes: strongly connected.
    arcs = [(i, (i + 1) % 6) for i in range(6)] + [((i + 1) % 6, i) for i in range(6)]
    arcs += [(0, 3), (3, 0), (1, 4), (4, 1)]
    tail = np.array([a for a, _ in arcs]); head = np.array([b for _, b in arcs])
    rng = np.random.default_rng(1)
    c = rng.uniform(0.5, 2.0, len(arcs)).astype(np.float32)
    w = rng.uniform(0.5, 2.0, (6, 6)).astype(np.float32)
    return 6, tail, head, c, w


class Traffic(ocs.LinearOperator):
    def __init__(self, n, m, tail, head):
        super().__init__((n * (n - 1), m * n))
        self.n, self.m = n, m
        self.tail, self.head = jnp.asarray(tail), jnp.asarray(head)

    def matvec(self, x):
        n, m = self.n, self.m
        G = x.reshape(m, n)
        P = (jax.ops.segment_sum(G, self.tail, num_segments=n)
             - jax.ops.segment_sum(G, self.head, num_segments=n))
        return P.reshape(-1)[1:].reshape(n - 1, n + 1)[:, :-1].reshape(-1)

    def rmatvec(self, v):
        n = self.n
        V = v.reshape(n - 1, n)
        Q = jnp.concatenate([jnp.zeros((1,), v.dtype),
                             jnp.concatenate([V, jnp.zeros((n - 1, 1), v.dtype)], 1).reshape(-1)]).reshape(n, n)
        return (Q[self.tail] - Q[self.head]).reshape(-1)


def _offdiag(P):
    n = P.shape[0]
    return P.reshape(-1)[1:].reshape(n - 1, n + 1)[:, :-1].reshape(-1)


def _reference(n, tail, head, c, w):
    import cvxpy as cp
    m = tail.size
    G = cp.Variable((m, n), nonneg=True)
    S = np.zeros((n, m)); S[tail, np.arange(m)] += 1; S[head, np.arange(m)] -= 1
    P = S @ G
    mask = ~np.eye(n, dtype=bool)
    T = cp.hstack([P[j, i] for j in range(n) for i in range(n) if mask[j, i]])
    wv = _offdiag(w.astype(np.float64).T)
    prob = cp.Problem(cp.Minimize(-wv @ cp.log(T)), [cp.sum(G, axis=1) <= c])
    prob.solve(solver=cp.CLARABEL)
    return prob.value


def _anchor(n, tail, head, c):
    from scipy.sparse.csgraph import shortest_path
    import scipy.sparse as sp
    m = tail.size
    rev = sp.csr_matrix((np.ones(m), (head, tail)), shape=(n, n))
    dist, pred = shortest_path(rev, unweighted=True, return_predecessors=True)
    G = np.zeros((m, n))
    for i in range(n):
        for j in range(n):
            u = j
            while u != i:
                p = pred[i, u]
                arc = np.nonzero((tail == u) & (head == p))[0][0]
                G[arc, i] += 1.0
                u = p
    alpha = np.min(c / np.maximum(G.sum(1), 1e-30)) * 0.999
    return (alpha * G).astype(np.float32).reshape(-1)


def _family(**options):
    n, tail, head, c, w = _network()
    m = tail.size
    x = ocs.Variable(m * n)
    K = Traffic(n, m, tail, head)
    wv = _offdiag(w.astype(np.float64).T).astype(np.float32)
    prob = ocs.minimize([ocs.capped_simplex(x, c, n), ocs.log_utility(K @ x, wv)])
    return prob.compile(**options), K, (n, tail, head, c, w)


@pytest.mark.parametrize("variant,extra", [
    ("standard", {"primal_weight": 10.0}),
    ("relaxed", {"adaptive_omega": True}),
    ("relaxed", {"adaptive_omega": True, "retain_primal": True}),
])
def test_log_flow_matches_reference(variant, extra):
    comp, K, (n, tail, head, c, w) = _family(tol=1e-4, max_blocks=2000, pdhg_variant=variant,
                                            gap_check_growth=1.0, gap_checks=2000, **extra)
    s = comp.solve_instance({})
    assert s.status == "solved"
    ref = _reference(n, tail, head, c, w)
    J = float(s.objective_primal_value)
    assert abs(J - ref) <= 2e-4 * abs(ref)
    G = np.asarray(s.x).reshape(tail.size, n)
    assert G.min() >= 0 and np.all(G.sum(1) <= c * (1 + 1e-6))
    if variant == "relaxed":
        assert s.primal_weight is not None and np.isfinite(s.primal_weight)
    packet = comp.objective_bound(s.x, s.y, {}, recover=False)
    assert comp.acceptance(packet)["target_met"]


def test_anchor_returns_a_mix_and_certifies():
    comp, K, (n, tail, head, c, w) = _family(tol=1e-4, max_blocks=2000, pdhg_variant="relaxed",
                                            adaptive_omega=True, gap_check_growth=1.0, gap_checks=2000)
    anchor = _anchor(n, tail, head, c)
    T_a = np.asarray(K.matvec(jnp.asarray(anchor)))
    assert T_a.min() > 0
    s = comp.solve_instance({}, anchor=anchor)
    assert s.status == "solved"
    assert s.anchor_theta is not None and 0.0 <= s.anchor_theta <= 1.0
    G = np.asarray(s.x).reshape(tail.size, n)
    assert G.min() >= 0 and np.all(G.sum(1) <= c * (1 + 1e-5))
    with pytest.raises(ValueError):
        comp.solve_instance({}, anchor=anchor[:-1])


def test_warm_start_carries_the_weight():
    comp, _K, _ = _family(tol=1e-4, max_blocks=2000, pdhg_variant="relaxed", adaptive_omega=True,
                          gap_check_growth=1.0, gap_checks=2000)
    s = comp.solve_instance({})
    again = comp.solve_instance({}, (s.x, s.y_iterate, s.primal_weight))
    assert again.status == "solved" and again.iters <= s.iters


def test_operator_norm_bound_needs_a_bound():
    n, tail, head, c, w = _network()
    m = tail.size
    x = ocs.Variable(m * n)
    K = Traffic(n, m, tail, head)
    wv = _offdiag(w.astype(np.float64).T).astype(np.float32)
    prob = ocs.minimize([ocs.capped_simplex(x, c, n), ocs.log_utility(K @ x, wv)])
    with pytest.raises(ValueError):
        prob.compile(equilibrate="scalar", operator_norm="bound")
    degree = np.bincount(tail, minlength=n) + np.bincount(head, minlength=n)
    K.norm_bound = float(np.sqrt(2 * degree.max()))
    comp = prob.compile(equilibrate="scalar", operator_norm="bound", pdhg_variant="relaxed",
                        adaptive_omega=True, tol=1e-4, max_blocks=2000,
                        gap_check_growth=1.0, gap_checks=2000)
    assert comp.solve_instance({}).status == "solved"


def test_relaxation_is_validated():
    n, tail, head, c, w = _network()
    m = tail.size
    x = ocs.Variable(m * n)
    prob = ocs.minimize([ocs.capped_simplex(x, c, n),
                         ocs.log_utility(Traffic(n, m, tail, head) @ x, 1.0)])
    with pytest.raises(ValueError):
        prob.compile(pdhg_variant="relaxed", relaxation=2.0)
