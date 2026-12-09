"""equilibrate="ras" (named "exact" before 2026-12-08) is operator only.

The RAS alternation of ``ocs.solver.equilibrate_ras`` estimates the squared
row and column sums of the scaled operator from sign probes through matvec
and rmatvec. It never calls an operator's squared-entry oracle
(``sq_matvec``), reads no array and no declared fact, and runs the same way
on an opaque operator as on a shipped class (Miria, 2026-12-08: the opt-in
paths are made operator pure by probe estimation).

What is asserted: the oracle is never reached; the estimated scaling
equilibrates a badly scaled matrix nearly as well as RAS on the exact squared
entries (which this test forms, reference side only); the scaled operator's
norm sits at the safety factor; and an opaque wrapper compiles and solves to
the same point. The solve tests name the release default criterion,
``accuracy="relative_residuals"``, because tests/conftest.py pins the certified
gap in every file it does not exempt.
"""
import numpy as np
import jax.numpy as jnp
import pytest

import ocs
from ocs.solver.equilibrate_ras import ras_equilibration

F32 = np.float32


class NoSquares(ocs.Dense):
    """A Dense operator whose squared-entry oracle raises."""

    def sq_matvec(self, x):
        raise AssertionError("equilibrate='ras' reached the squared-entry oracle")

    def sq_rmatvec(self, y):
        raise AssertionError("equilibrate='ras' reached the squared-entry oracle")


def badly_scaled(rng, m, n, rows=3.0, cols=2.0):
    A = rng.normal(size=(m, n))
    A *= np.exp(rng.uniform(-rows, rows, m))[:, None]
    A *= np.exp(rng.uniform(-cols, cols, n))[None, :]
    return A.astype(F32)


def mildly_scaled(rng, m, n):
    # The solve tests use a milder spread: on the badly scaled draws the RAS
    # scaling ends "inaccurate" within the default budget, with the entry
    # version (before 2026-12-08) as with the probe version.
    return badly_scaled(rng, m, n, rows=1.0, cols=0.5)


def nvar(x):
    """Bradley's normalized variance d var(x) / ||x||^2 (0 = all equal)."""
    x = np.asarray(x, np.float64)
    return float(x.size * np.var(x) / np.dot(x, x))


def ras_reference(A, iters=500):
    """RAS on the exact squared entries, float64, reference side only."""
    M = np.asarray(A, np.float64) ** 2
    m, n = M.shape
    r, s = np.sqrt(n / m), np.sqrt(m / n)
    u, v = np.zeros(m), np.zeros(n)
    for _ in range(iters):
        u = u + 0.5 * (np.log(r) - np.log(np.exp(2 * u) * (M @ np.exp(2 * v))))
        v = v + 0.5 * (np.log(s) - np.log(np.exp(2 * v) * (M.T @ np.exp(2 * u))))
    return np.exp(2 * u), np.exp(2 * v)


def balance(A, sigma, tau):
    """nvar of the squared row and column sums of diag(sqrt sigma) A diag(sqrt tau)."""
    M = np.asarray(A, np.float64) ** 2
    sigma, tau = np.asarray(sigma, np.float64), np.asarray(tau, np.float64)
    return nvar(sigma * (M @ tau)), nvar(tau * (M.T @ sigma))


def test_the_probe_ras_equilibrates_nearly_as_well_as_ras_on_the_entries():
    rng = np.random.default_rng(3)
    m, n = 60, 40
    A = badly_scaled(rng, m, n)
    Aj = jnp.asarray(A)
    tau, sigma, nrm = ras_equilibration(lambda x: Aj @ x, lambda y: Aj.T @ y, n, m)
    before = balance(A, np.ones(m), np.ones(n))
    after = balance(A, sigma, tau)
    s_ref, t_ref = ras_reference(A)
    exact = balance(A, s_ref, t_ref)
    print(f"nvar rows/cols before {before}, probe RAS {after}, entry RAS {exact}")
    # nvar lies in [0, 1): above 0.5 means a few rows or columns carry most of the energy
    assert before[0] > 0.5 and before[1] > 0.5, before
    assert max(after) <= 0.1, after
    assert max(exact) <= 1e-6, exact
    # the safety rescale: the scaled operator's norm sits at 0.9 (power estimate, a lower bound)
    scaled = np.sqrt(np.asarray(sigma, np.float64))[:, None] * A * np.sqrt(np.asarray(tau, np.float64))[None, :]
    top = float(np.linalg.norm(scaled, 2))
    assert 0.85 <= top <= 0.95, top
    assert np.isfinite(nrm) and nrm > 0


def test_the_squared_entry_oracle_is_never_reached():
    rng = np.random.default_rng(5)
    m, n = 30, 20
    A = mildly_scaled(rng, m, n)
    b = rng.normal(size=m).astype(F32)
    x = ocs.Variable(n)
    prob = ocs.minimize([ocs.nonneg(x), ocs.sum_squares(NoSquares(A) @ x - b)])
    comp = prob.compile(equilibrate="ras", accuracy="relative_residuals")
    assert comp.meta["equilibrate"] == "ras"
    s = comp.solve_instance({})
    assert str(s.status) == "solved", (s.status, s.accuracy_detail)


def test_the_former_name_exact_warns_and_runs_ras():
    rng = np.random.default_rng(5)
    m, n = 30, 20
    A = mildly_scaled(rng, m, n)
    b = rng.normal(size=m).astype(F32)
    x = ocs.Variable(n)
    prob = ocs.minimize([ocs.nonneg(x), ocs.sum_squares(ocs.Dense(A) @ x - b)])
    with pytest.warns(DeprecationWarning, match='equilibrate="ras"'):
        comp = prob.compile(equilibrate="exact", accuracy="relative_residuals")
    assert comp.meta["equilibrate"] == "ras"


@pytest.mark.parametrize("seed", [0, 1])
def test_an_opaque_operator_is_scaled_and_solved_like_the_shipped_class(seed):
    rng = np.random.default_rng(10 + seed)
    m, n = 36, 24
    A = mildly_scaled(rng, m, n)
    b = rng.normal(size=m).astype(F32)

    def family(wrap):
        x = ocs.Variable(n)
        op = ocs.Dense(A)
        if wrap:
            op = ocs.LinearOperator.from_forward(op.matvec, n=n, m=m)
        return ocs.minimize([ocs.nonneg(x), ocs.pinball(op @ x - b, 0.75)])

    shipped = family(False).compile(equilibrate="ras", accuracy="relative_residuals")
    wrapped = family(True).compile(equilibrate="ras", accuracy="relative_residuals")
    assert abs(shipped.meta["scaled_norm"] - wrapped.meta["scaled_norm"]) <= 1e-4 * shipped.meta["scaled_norm"]
    a, c = shipped.solve_instance({}), wrapped.solve_instance({})
    assert str(a.status) == str(c.status) == "solved", (a.status, c.status)
    np.testing.assert_allclose(np.asarray(a.x), np.asarray(c.x), rtol=1e-2, atol=1e-3)
