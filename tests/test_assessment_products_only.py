"""The certified-gap assessment reaches an operator only through its products.

Since 2026-12-09 the coupling of a NonNeg or L1 family is decided twice: in
float32, and on the operators' own adjoints recomputed in float64.  No
operator entry, array, class or declared fact is read, so a bin-packing
operator and an opaque closure with the same products are assessed alike.
These tests check the guarantee on the bin-packing LP against independent
NumPy float64 arithmetic on the represented data:

* through either operator, every certifying dual is dual feasible in float64
  and its bound is at most the LP optimum.
* a dual whose coupling is violated is refused through either operator.
"""
import numpy as np
import jax.numpy as jnp
import pytest

import ocs


def _instance(I=60, B=7, R=2, seed=0):
    rng = np.random.default_rng(seed)
    Rmat = rng.uniform(0.5, 2.0, (R, I)).astype(np.float32)
    caps = rng.uniform(5.0, 10.0, (R, B)).astype(np.float32)
    rhs = np.concatenate([np.ones(I, np.float32), caps.ravel()])
    cost = -np.repeat(rng.uniform(1, 8, I).astype(np.float32), B)
    return {"Rmat": Rmat, "I": I, "B": B, "R": R, "rhs": rhs, "c": cost}


def _operators(inst):
    K = ocs.Weighted(ocs.BinPack(inst["Rmat"], inst["B"]), -1.)
    m, n = K.shape
    closure = ocs.LinearOperator.from_forward(lambda v: K.matvec(v), n=n, m=m)
    return {"binpack": K, "closure": closure}


def _compile(op, inst):
    x = ocs.Variable(inst["I"] * inst["B"])
    prob = ocs.minimize([ocs.nonneg(x), ocs.nonneg(op @ x + ocs.Parameter("rhs"))],
                        cost=ocs.Parameter("c"))
    return prob.compile(tol=1e-3, max_blocks=400, primal_weight=10.0)


def _coupling64(inst, y):
    """z = -K^T y - c in float64 for K = -BinPack, from the represented data."""
    I, B, R = inst["I"], inst["B"], inst["R"]
    y64 = np.asarray(y, np.float64)
    R64 = inst["Rmat"].astype(np.float64)
    bpty = (y64[:I, None] + R64.T @ y64[I:].reshape(R, B)).ravel()     # BinPack^T y
    return bpty - inst["c"].astype(np.float64)                         # -(-BinPack)^T y - c


def _member64(inst, y):
    y64 = np.asarray(y, np.float64)
    return bool(np.all(y64 <= 0.0) and np.all(_coupling64(inst, y64) <= 0.0))


def _optimum(inst):
    pytest.importorskip("scipy")
    from scipy import sparse
    from scipy.optimize import linprog
    I, B, R = inst["I"], inst["B"], inst["R"]
    R64 = inst["Rmat"].astype(np.float64)
    assign = sparse.kron(sparse.eye(I), np.ones((1, B)))
    usage = sparse.vstack([sparse.kron(sparse.csr_matrix(R64[k:k + 1]), sparse.eye(B))
                           for k in range(R)])
    res = linprog(inst["c"].astype(np.float64), A_ub=sparse.vstack([assign, usage]).tocsr(),
                  b_ub=inst["rhs"].astype(np.float64), bounds=(0, None), method="highs")
    assert res.status == 0, res.message
    return float(res.fun)


@pytest.fixture(scope="module")
def solved():
    inst = _instance()
    comps = {name: _compile(op, inst) for name, op in _operators(inst).items()}
    data = {"rhs": jnp.asarray(inst["rhs"]), "c": jnp.asarray(inst["c"])}
    sol = comps["binpack"].solve_instance(data)
    return inst, comps, data, sol


def test_certifying_duals_are_feasible_through_either_operator(solved):
    inst, comps, data, sol = solved
    p_star = _optimum(inst)
    for name, comp in comps.items():
        for recover in (False, True):
            rep = comp.objective_bound(sol.x, sol.y, data, recover=recover, return_dual=True)
            assert rep["coupling_arithmetic_guard"] == "float64_adjoint_products", name
            if recover:
                assert rep["objective_lower_bound_available"], name
            if rep["objective_lower_bound_available"]:
                assert _member64(inst, rep["certifying_dual"]), (name, recover)
                assert rep["objective_lower_bound"] <= p_star + 1e-6 * abs(p_star), (name, recover)


def test_violated_coupling_is_refused_through_either_operator(solved):
    inst, comps, data, sol = solved
    I = inst["I"]
    good = np.asarray(comps["binpack"].objective_bound(sol.x, sol.y, data, return_dual=True)
                      ["certifying_dual"], np.float32)
    assert _member64(inst, good)
    # Lower one task's assignment multiplier below the largest need of its
    # columns: that task's coupling is then violated by a clear margin.
    z = _coupling64(inst, good).reshape(I, inst["B"])
    alpha = -good[:I].astype(np.float64)
    need = alpha[:, None] + z                                   # alpha_i >= need_ib is the coupling
    task = int(np.argmax(need.max(axis=1)))
    top = need[task].max()
    assert top > 0
    bad = good.copy()
    bad[task] = np.float32(-(top * (1 - 1e-3)))
    assert not _member64(inst, bad)
    for name, comp in comps.items():
        rep = comp.objective_bound(sol.x, jnp.asarray(bad), data, recover=False)
        assert not rep["objective_lower_bound_available"], name
        assert "coupling" in rep["supplied_dual_status"], name
