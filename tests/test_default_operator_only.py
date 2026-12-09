"""The default configuration is operator only (2026-12-08).

With default options the compiler reaches each operator only through its
forward and adjoint products: the routing, the scaling and the stopping test
never read an operator's class, entries or declared facts beyond the identity
test of the paper's primal block rule. Two former exceptions were removed:

* a declared Diagonal least-squares term was folded into the primal step,
  which used the diagonal's entries (now it is a dual term like any other);
* a family whose operators all declared ``well_conditioned`` (FFTMask) skipped
  SMFE and took one scalar step (now SMFE runs, from products, as on any
  family, and since 2026-12-09 the opt-in ``equilibrate="construct"`` path
  builds its metric from products on such a family too).

Each test compiles the same problem twice, once with the shipped operator class
and once with an opaque ``LinearOperator.from_forward`` wrapper of the same
forward map, and asserts that the default path cannot tell them apart.
"""
import jax.numpy as jnp
import numpy as np

import ocs

F32 = np.float32


def opaque(op):
    """The same forward map with nothing else exposed (adjoint from the transpose)."""
    return ocs.LinearOperator.from_forward(op.matvec, n=op.shape[1], m=op.shape[0])


def roles_rows(comp):
    return [(t["role"], t["rows"]) for t in comp.meta["routing"]["terms"]]


def test_an_all_fftmask_family_is_scaled_by_smfe_from_products():
    n = 64
    rng = np.random.default_rng(5)
    idx1 = np.sort(rng.choice(n, size=20, replace=False))
    idx2 = np.sort(rng.choice(n, size=12, replace=False))
    b1 = rng.normal(size=2 * idx1.size).astype(F32)
    b2 = rng.normal(size=2 * idx2.size).astype(F32)

    def family(wrap):
        x = ocs.Variable(n)
        f1, f2 = ocs.FFTMask(idx1, n), ocs.FFTMask(idx2, n)
        if wrap:
            f1, f2 = opaque(f1), opaque(f2)
        return ocs.minimize([ocs.sum_squares(f1 @ x - b1), ocs.l1(f2 @ x - b2)])

    shipped = family(False).compile()
    wrapped = family(True).compile()
    assert all(getattr(t.op, "well_conditioned", False) for t in family(False).terms)
    assert shipped.meta["equilibrate"] == wrapped.meta["equilibrate"] == "sgd"
    assert roles_rows(shipped) == roles_rows(wrapped) == [("dual", [0, 40]), ("dual", [40, 64])]
    a, b = shipped.solve_instance({}), wrapped.solve_instance({})
    assert str(a.status) == str(b.status) == "solved", (a.status, b.status)
    np.testing.assert_allclose(np.asarray(a.x), np.asarray(b.x), rtol=1e-2, atol=1e-3)


def test_a_diagonal_ridge_is_routed_and_scaled_like_an_opaque_operator():
    n, m = 16, 24
    rng = np.random.default_rng(7)
    A = rng.normal(size=(m, n)).astype(F32)
    b = rng.normal(size=m).astype(F32)
    d = np.exp(rng.uniform(-0.5, 0.5, n)).astype(F32)

    def family(wrap):
        x = ocs.Variable(n)
        ridge = ocs.Diagonal(d)
        if wrap:
            ridge = opaque(ridge)
        return ocs.minimize([ocs.sum_squares(ridge @ x), ocs.pinball(ocs.Dense(A) @ x - b, 0.75)])

    shipped = family(False).compile()
    wrapped = family(True).compile()
    assert shipped.meta["folded_diagonal_quadratic"] is False
    assert shipped.meta["routing"]["folded"] is False
    assert roles_rows(shipped) == roles_rows(wrapped) == [("dual", [0, n]), ("dual", [n, n + m])]
    assert shipped.m == wrapped.m == n + m
    assert shipped.meta["equilibrate"] == wrapped.meta["equilibrate"] == "sgd"
    a, b = shipped.solve_instance({}), wrapped.solve_instance({})
    assert str(a.status) == str(b.status) == "solved", (a.status, b.status)
    np.testing.assert_allclose(np.asarray(a.x), np.asarray(b.x), rtol=1e-2, atol=1e-3)
