"""A full metric on equality rows (0.3.9): ``metric_classes={term: ("full", "term", k)}`` on an ``Equality`` block.

The equality block is the indicator of {0}, so its prox is 0 and the prox of its conjugate (f* = 0) is the identity
under every metric.  A shared full k x k metric on the term's rows is therefore exact: it acts only through the dual
step, which whitens rows that are correlated within each group of k.  The tests check the closed forms, and that an
LP whose equality rows are correlated in pairs solves to the same optimum with the declared full metric as with the
default, the metric recorded as the equality kind.
"""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

import ocs
from ocs.prox import block_metric as bm
from ocs.prox.base import _Scaled
from ocs.prox.library import Equality


def test_equality_is_a_quadratic_kind():
    assert bm.quadratic_structure(Equality(), 4)[0] == "equality"
    assert bm.quadratic_structure(_Scaled(Equality(), 3.0), 4)[0] == "equality"


def _shape(k=2, seed=0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(k, k)))
    w = np.array([1.0, 25.0][:k])
    metric = bm.BlockMetric(w, Q, (0, 3))
    return bm.QuadraticShape(metric, Equality(), 3 * k)


def test_closed_forms_are_exact_under_a_rotated_metric():
    shape = _shape()
    v = jnp.asarray(np.random.default_rng(1).normal(size=(3, 2)), jnp.float32)
    c = jnp.full((3, 1), 0.7, jnp.float32)
    y, z = bm.quadratic_moreau_rows(v, c, shape, return_primal=True)
    np.testing.assert_array_equal(np.asarray(y), np.asarray(v))      # prox of f* = 0: the identity
    np.testing.assert_array_equal(np.asarray(z), 0.0)                # prox of the indicator of {0}: zero
    np.testing.assert_array_equal(np.asarray(bm.prox_quadratic_rows(v, c, shape)), 0.0)
    assert shape.describe()["quadratic"]["kind"] == "equality"


def _lp(m_pairs=64, n=256, corr=0.98, seed=0):
    """minimize c^T x subject to K x = b, x >= 0, the rows of K correlated in pairs."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(m_pairs, n))
    other = corr * base + np.sqrt(1 - corr ** 2) * rng.normal(size=(m_pairs, n))
    Kd = np.stack([base, other], axis=1).reshape(2 * m_pairs, n).astype(np.float32) / np.sqrt(n)
    x0 = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    b = (Kd @ x0).astype(np.float32)
    c = rng.uniform(0.5, 1.5, size=n).astype(np.float32)
    K = ocs.LinearOperator.from_forward(lambda v: jnp.asarray(Kd) @ v, n=n, m=2 * m_pairs)
    x = ocs.Variable(n)
    fam = ocs.minimize([ocs.nonneg(x), ocs.equality(K @ x - ocs.Parameter("b"))], cost=ocs.Parameter("c"))
    return fam, {"b": jnp.asarray(b), "c": jnp.asarray(c)}


def _equality_term(fam, **kw):
    probe = fam.compile(equilibrate="construct", max_blocks=1, **kw)
    return [t["term"] for t in probe.meta["effective_metric"]["terms"] if t["block"] == "Equality"][0]


def test_full_metric_on_correlated_equality_rows_reaches_the_same_optimum():
    fam, data = _lp()
    kw = dict(tol=1e-4, block=100, max_blocks=2000, accuracy="relative_residuals")
    base = fam.compile(**kw).solve_instance(data)
    eq = _equality_term(fam, tol=1e-4, accuracy="relative_residuals")
    comp = fam.compile(equilibrate="construct", metric_classes={eq: ("full", "term", 2)}, **kw)
    import json
    terms = [t for t in comp.meta["effective_metric"]["terms"] if t["block"] == "Equality"]
    assert terms and '"equality"' in json.dumps(terms[0], default=str), terms
    full = comp.solve_instance(data)
    assert base.status == "solved" and full.status == "solved"
    cb = np.asarray(data["c"], np.float64)
    jb, jf = float(cb @ np.asarray(base.x, np.float64)), float(cb @ np.asarray(full.x, np.float64))
    assert abs(jf - jb) <= 2e-3 * max(abs(jb), 1.0), (jf, jb)
    assert float(np.min(np.asarray(full.x))) >= -1e-6
