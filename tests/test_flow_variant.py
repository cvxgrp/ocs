"""The flow variants (0.3.9): ``ocs.variants.StreamedFlow`` and ``ocs.variants.FlowKernel``.

Both run the iteration that ``compile`` builds for the weighted-log multicommodity flow

    minimize -sum_{i != j} w_ij log T_ij  subject to  G >= 0,  G 1 <= c,  T = traffic(G),

StreamedFlow by blocks of arcs and FlowKernel with the primal pass of each iteration fused into
one GPU kernel.  On a small network these tests check them against the library: the operator norm
estimate, the residual pair at the same point, and the number of iterations of a solve, with the
weight updated throughout and with the weight held after a few blocks (the library's
``adaptive_blocks``, the variants' ``omega_freeze``).

Since 2026-12-08 the variants take their steps from the power estimate of ||K||_2 from products
(``STEP_NORM_ITERS`` steps), not from the degree bound sqrt(2 d_max).  The library is given the
same number through its scalar path's declared norm (``operator_norm="bound"``), only so that the
two run the same steps; the variants themselves read nothing but products.
"""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

import ocs
from ocs.solver.equilibrate import _power_norm, STEP_NORM_ITERS
from ocs.solver.flow_stream import StreamedFlow, power_norm_chunked, to_q

TOL = 1e-2


class Traffic(ocs.LinearOperator):
    """x = vec(G), G (m x n): T = S_tail G - S_head G without its diagonal (the pairs i != j)."""

    def __init__(self, n, m, tail, head):
        super().__init__((n * (n - 1), m * n))
        self.n, self.m = n, m
        self.tail = jnp.asarray(tail, jnp.int32)
        self.head = jnp.asarray(head, jnp.int32)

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
                             jnp.concatenate([V, jnp.zeros((n - 1, 1), v.dtype)], axis=1).reshape(-1)]
                            ).reshape(n, n)
        return (Q[self.tail] - Q[self.head]).reshape(-1)


def _network(n=12, k=3, seed=0):
    """Nodes in the unit square, each joined both ways to its k nearest neighbors."""
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2))
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    np.fill_diagonal(d, np.inf)
    arcs = set()
    for i in range(n):
        for j in np.argsort(d[i])[:k]:
            arcs.add((i, int(j)))
            arcs.add((int(j), i))
    arcs = sorted(arcs)
    tail = np.array([a for a, _ in arcs], np.int32)
    head = np.array([b for _, b in arcs], np.int32)
    caps = rng.uniform(1.0, 2.0, tail.size).astype(np.float32)
    w = rng.uniform(0.5, 1.5, n * (n - 1)).astype(np.float32)
    return dict(n=n, m=int(tail.size), tail=tail, head=head, caps=caps, w=w, pts=pts)


@pytest.fixture(scope="module")
def net():
    return _network()


def _library(net, **kw):
    n, m = net["n"], net["m"]
    x = ocs.Variable(m * n, name="G")
    T = Traffic(n, m, net["tail"], net["head"])
    # the variants' step norm, handed to the library only so both take the same steps
    T.norm_bound = power_norm_chunked(n, net["tail"], net["head"], iters=STEP_NORM_ITERS)
    prob = ocs.minimize([ocs.capped_simplex(x, net["caps"], n), ocs.log_utility(T @ x, net["w"])])
    cfg = dict(adaptive_omega=True, equilibrate="scalar", operator_norm="bound", dual_routes=[],
               tol=TOL, max_blocks=2000, accuracy="relative_residuals")
    cfg.update(kw)
    ws = (jnp.zeros(m * n, jnp.float32), jnp.full(n * (n - 1), -1.0, jnp.float32))
    return T, prob.compile(**cfg), ws


def _streamed(net, **kw):
    kw = {"dtype": "float32", "block_bytes": 16 * net["n"] * 4, "aux": "device", **kw}
    return StreamedFlow(net["n"], net["tail"], net["head"], net["caps"], net["w"], **kw)


def test_operator_norm_matches_the_library_estimate(net):
    T, _, _ = _library(net)
    tree = float(_power_norm(T.matvec, T.rmatvec, net["m"] * net["n"]))
    chunked = power_norm_chunked(net["n"], net["tail"], net["head"], block_bytes=16 * net["n"] * 4)
    assert abs(chunked - tree) <= 1e-4 * tree
    # the step norm: the same power steps, continued, from the same start
    tree_s = float(_power_norm(T.matvec, T.rmatvec, net["m"] * net["n"], iters=STEP_NORM_ITERS))
    sf = _streamed(net)
    assert abs(sf.step_norm - tree_s) <= 1e-4 * tree_s
    assert sf.tau == sf.sigma == np.float32(0.99 / sf.step_norm)


def test_the_steps_come_from_products_and_satisfy_the_step_condition(net):
    """tau sigma ||K||^2 < 1 against ||K|| from a dense SVD (reference side only), and the
    steps do not depend on how the arcs are blocked."""
    T, _, _ = _library(net)
    N = net["m"] * net["n"]
    K = np.stack([np.asarray(T.matvec(jnp.asarray(e, jnp.float32))) for e in np.eye(N, dtype=np.float32)], 1)
    top = float(np.linalg.norm(K.astype(np.float64), 2))
    a, b = _streamed(net), _streamed(net, block_bytes=4 * net["n"] * 4)
    assert a.step_norm == b.step_norm and a.tau == b.tau
    assert a.step_norm <= top * (1 + 1e-6) and a.step_norm >= 0.995 * top, (a.step_norm, top)
    assert float(a.tau) * float(a.sigma) * top ** 2 < 1.0


def test_residual_pair_matches_the_library_certificate(net):
    _, comp, ws = _library(net)
    s = comp.solve_instance({}, ws)
    sf = _streamed(net)
    G = np.asarray(s.x).reshape(net["m"], net["n"])
    xh = [jnp.asarray(G[b * sf.mb:(b + 1) * sf.mb]) for b in range(sf.nb)]
    pad = sf.nb * sf.mb - net["m"]
    if pad:
        xh[-1] = jnp.concatenate([xh[-1], jnp.zeros((pad, net["n"]), jnp.float32)])
    sf._tol = TOL
    chk = sf.residual(xh, jnp.asarray(to_q(np.asarray(s.y, np.float32), net["n"])))
    cert = comp.certificate(s.x, s.y, {})
    for key in ("r_primal", "r_dual"):
        ref = float(cert[key])
        assert abs(chk[key] - ref) <= 1e-3 * max(abs(ref), 1e-12), (key, chk[key], ref)


@pytest.mark.parametrize("freeze", [None, 3])
def test_streamed_flow_takes_the_library_iterations(net, freeze):
    _, comp, ws = _library(net, adaptive_blocks=freeze)
    s = comp.solve_instance({}, ws)
    assert s.status == "solved"
    sf = _streamed(net, omega_freeze=freeze)
    assert sf.nb > 1                                  # several arc blocks
    r = sf.solve(TOL, 2000, dual_start=-1.0)
    assert r["termination"] == "solved" and r["check"]["residual"] <= TOL
    assert r["iters"] == s.iters


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="the fused kernel needs a GPU with Triton")
@pytest.mark.parametrize("freeze", [None, 3])
def test_flow_kernel_takes_the_streamed_iterations(net, freeze):
    from ocs.variants import FlowKernel
    sf = _streamed(net, omega_freeze=freeze)
    r = sf.solve(TOL, 2000, dual_start=-1.0)
    fk = FlowKernel(net["n"], net["tail"], net["head"], net["caps"], net["w"], omega_freeze=freeze,
                    node_order=net["pts"])
    k = fk.solve(TOL, 2000, dual_start=-1.0)
    assert k["termination"] == "solved" and k["iters"] == r["iters"]
    G = fk.flow(k["xh"])
    assert G.shape == (net["m"], net["n"]) and np.all(G >= 0)
    assert np.all(G.sum(axis=1) <= net["caps"] * (1 + 1e-6))


def test_flow_kernel_defaults_are_the_reported_configuration():
    import inspect
    from ocs.variants import FlowKernel
    p = inspect.signature(FlowKernel.__init__).parameters
    assert p["arc_order"].default == "tail" and p["omega_freeze"].default == 20
    assert p["dtype"].default == "float32" and p["aux"].default == "device"
    assert inspect.signature(StreamedFlow.__init__).parameters["rho"].default == 1.0


@pytest.mark.parametrize("bad", [dict(rho=0.0), dict(rho=2.0), dict(omega_freeze=-1), dict(omega_freeze=2.5)])
def test_argument_checks(net, bad):
    with pytest.raises(ValueError):
        _streamed(net, **bad)
