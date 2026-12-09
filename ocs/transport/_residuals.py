"""Relative residuals (criterion e-stop-res) of a returned transport pair.

The transport problem

    minimize  sum(C*X) + reg/2 ||X||_F^2   subject to  X >= 0,  X 1 = p,  X^T 1 = q

has the block form the general path compiles it to (``ocs.minimize`` with the
nonnegative quadratic as the primal block and one equality block on
``ocs.MarginalOperator``, as in the general-method OT runs):

* x = vec(X) (row-major), linear cost c = vec(C);
* one dual block, f_1 the indicator of {0}, K_1 x = (X 1, X^T 1),
  b_1 = -(p, q);
* the primal block g(x) = reg/2 ||x||^2 + I(x >= 0), with K = I and b = 0.

Its dual y_1 = (y_r, y_c) is the minimization-saddle pair of potentials of the
transport recurrence, the NEGATIVE of the returned maximizing potentials.
The residuals are those of ``ocs.solver.stopping.make_pair_residual_components``
for these blocks, term for term:

    y_g = -(K_1^T y_1 + c),  nu_1 = ||K_1||_2 (power estimate),  theta = FLOOR,
    C = max(nu_1 ||y_1||, ||c||, ||y_g||),  Y_1 = max(||y_1||, theta C / nu_1),
    P_1 = max(||K_1 x||, ||b_1||),  t_1 = P_1 / Y_1,
    zbar_1 = 0,  ybar_1 = y_1 + s_1 / t_1          (s_1 = K_1 x + b_1),
    P_g = ||x||,  Y_g = max(||K_1^T y_1||, ||c||, theta C),  t_g = P_g / Y_g,
    zbar_g = prox_{t_g g}(x + t_g y_g),  ybar_g = y_g + (x - zbar_g) / t_g,
    e_p = max(||s_1|| / P_1, ||x - zbar_g|| / P_g),
    D = max(||K_1^T ybar_1||, ||c||, ||ybar_g||, theta nu_1 ||ybar_1||),
    e_d = ||K_1^T ybar_1 + c + ybar_g|| / D,

with 0/0 = 0, the zero-scale conventions of ``_exact_pair``, and the zero-dual
case of the indicator block (y_1 = 0 gives the pair (0, 0)).  They depend on
the pair and the data alone.  nu_1 is the 20-step power estimate of ||K_1||_2
from the operator's products (``_norm.residual_norm``), the block norm the
general path's compile estimates; no closed form of its spectrum is used.  The zero pair of the general path does not
apply, since g has no minimizer known to the evaluator and c is the cost.  The
general path's separate domain guards are not part of e_p and e_d and are not
applied here.

The operator K_1 is used only through its products (row and column sums and
the outer-sum adjoint).  Every n^2-sized quantity enters through sums over
row blocks, so the same code evaluates a resident plan (fixed row blocks of
about ``BLOCK_ENTRIES`` entries, in one loop) and a streamed plan (its own
row blocks, two passes): no dense float64 plan or cost is ever held beyond
one block.  Arithmetic is float64,
as in the transport's existing assessment.  ``marginal_scale`` multiplies
K_1 and b_1 (the rescaled family of the invariance paragraph); it is 1 for
the problem itself.
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from ..prox.library import Equality
from ..solver.stopping import FLOOR, _exact_pair, relative_ratio, stable_norm
from ._norm import residual_norm

#: Selectable acceptance tests of the transport interface.
#: ``"relative_residuals"``: e_p <= tol and e_d <= tol (criterion e-stop-res).
#: ``"marginal_bracket"``: the former test, relative marginal error, relative
#: negative part and relative objective bracket each <= 1e-3. Structure-using:
#: it rounds the plan with row and column scalings (see _assessment.py).
CRITERIA = ("relative_residuals", "marginal_bracket")
TOLERANCE = 1e-3
f64 = jnp.float64
_EQUALITY = Equality()


def check_accuracy(accuracy, default):
    criterion = default if accuracy is None else accuracy
    if not isinstance(criterion, str) or criterion not in CRITERIA:
        raise ValueError(f"accuracy must be one of {CRITERIA} (or None for the default "
                         f"{default!r}), got {accuracy!r}")
    return criterion


def passed(report):
    """The selected criterion's verdict for one transport report."""
    if report.get("accuracy_criterion") == "relative_residuals":
        return bool(report.get("residual_pass", False))
    return bool(report.get("gate_pass", False))


# ---------------------------------------------------------------- row-block terms
def init_first(n):
    """Pass-1 accumulators: row sums, column sums, (x2, c2, kty2, nonfinite, y_g2)."""
    return jnp.zeros(n, f64), jnp.zeros(n, f64), jnp.zeros(5, f64)


def first_block(acc, xb, cb, yr, yc, alpha, i0):
    """Row block [i0, i0 + rows) of pass 1: marginal sums and three norms."""
    rows_acc, cols_acc, sums = acc
    x = xb.astype(f64); c = cb.astype(f64); mb = x.shape[0]
    yrb = lax.dynamic_slice(yr, (i0,), (mb,))
    kty = alpha * (yrb[:, None] + yc[None, :])          # (K_1^T y_1) on the block
    nonfinite = 1.0 - (jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(c))).astype(f64)
    rows_acc = lax.dynamic_update_slice(rows_acc, jnp.sum(x, axis=1), (i0,))
    cols_acc = cols_acc + jnp.sum(x, axis=0)
    y_g = kty + c                                       # -(y_g) on the block
    sums = sums + jnp.stack([jnp.sum(x * x), jnp.sum(c * c), jnp.sum(kty * kty), nonfinite,
                             jnp.sum(y_g * y_g)])
    return rows_acc, cols_acc, sums


def middle(acc, p, q, yr, yc, reg, alpha, nu):
    """The O(n) step between the passes: block 1's exact pair and the steps.

    ``nu`` is the block norm ||K_1||_2 of the unscaled family, estimated from
    products outside any trace (``_norm.residual_norm``) and passed in.
    """
    rows_acc, cols_acc, sums = acc
    p = p.astype(f64); q = q.astype(f64); reg = jnp.asarray(reg, f64)
    kx = alpha * jnp.concatenate([rows_acc, cols_acc])
    l = -alpha * jnp.concatenate([p, q])
    s1 = kx + l
    y1 = jnp.concatenate([yr, yc])
    scale1 = jnp.maximum(stable_norm(kx), stable_norm(l))
    n = p.shape[0]
    x_norm = jnp.sqrt(sums[0]); cost_norm = jnp.sqrt(sums[1]); kty_norm = jnp.sqrt(sums[2])
    nu1 = alpha * jnp.asarray(nu, f64)
    y1_norm = stable_norm(y1)
    step_scale = jnp.maximum(jnp.maximum(nu1 * y1_norm, cost_norm), jnp.sqrt(sums[4]))
    dual1 = jnp.maximum(y1_norm, FLOOR * step_scale / nu1)
    err1, _zbar, ybar1 = _exact_pair(_EQUALITY, s1, y1, scale1, dual1)
    # Zero is a normal at every point of {0}: y_1 = 0 gives the pair (0, 0).
    projected = _EQUALITY.prox(s1, jnp.asarray(1.0, f64))
    feasibility = relative_ratio(stable_norm(s1 - projected), scale1)
    zero_dual = y1_norm == 0
    err1 = jnp.where(zero_dual, feasibility, err1)
    ybar1 = jnp.where(zero_dual, jnp.zeros_like(y1), ybar1)
    dual_g = jnp.maximum(jnp.maximum(kty_norm, cost_norm), FLOOR * step_scale)
    active_g = (x_norm > 0) & (dual_g > 0)
    step_g = jnp.where(active_g, x_norm / jnp.where(dual_g > 0, dual_g, 1.0), 1.0)
    finite = ((sums[3] == 0) & jnp.all(jnp.isfinite(p)) & jnp.all(jnp.isfinite(q))
              & jnp.all(jnp.isfinite(yr)) & jnp.all(jnp.isfinite(yc)) & jnp.isfinite(reg)
              & jnp.isfinite(kty_norm))
    target = jnp.sqrt(jnp.sum(p * p) + jnp.sum(q * q))
    marginal = relative_ratio(stable_norm(jnp.concatenate([rows_acc - p, cols_acc - q])), target)
    return dict(err1=err1, ybar_r=ybar1[:n], ybar_c=ybar1[n:], scale1=scale1, dual1=dual1,
                step1=jnp.where((scale1 > 0) & (dual1 > 0),
                                scale1 / jnp.where(dual1 > 0, dual1, 1.0), 1.0),
                x_norm=x_norm, cost_norm=cost_norm, kty_norm=kty_norm, dual_g=dual_g,
                nu_ybar1=nu1 * stable_norm(ybar1),
                active_g=active_g, step_g=step_g, reg=reg, finite=finite,
                marginal_relative=marginal)


def init_second():
    """Pass-2 accumulators: ||x - zbar_g||^2, ||ybar_g||^2, ||K^T ybar||^2, ||total||^2."""
    return jnp.zeros(4, f64)


def second_block(sums, xb, cb, yr, yc, ybr, ybc, step_g, active_g, reg, alpha, i0):
    """Row block of pass 2: the primal block's exact pair and the dual residual."""
    x = xb.astype(f64); c = cb.astype(f64); mb = x.shape[0]
    yrb = lax.dynamic_slice(yr, (i0,), (mb,))
    ybrb = lax.dynamic_slice(ybr, (i0,), (mb,))
    y_g = -(alpha * (yrb[:, None] + yc[None, :]) + c)    # -(K^T y + c) on the block
    # prox of t g, g = reg/2 ||.||^2 + I(. >= 0): the order of _LinQuad.prox.
    zbar = jnp.maximum((x + step_g * y_g) / (1.0 + step_g * reg), 0.0)
    d = x - zbar
    ybar_g = jnp.where(active_g, y_g + d / step_g, y_g)
    ktybar = alpha * (ybrb[:, None] + ybc[None, :])
    total = (ktybar + c) + ybar_g
    return sums + jnp.stack([jnp.sum(d * d), jnp.sum(ybar_g * ybar_g),
                             jnp.sum(ktybar * ktybar), jnp.sum(total * total)])


def final(mid, sums, tol):
    """e_p, e_d and the verdict from the two passes."""
    dist_g = jnp.sqrt(sums[0])
    x_norm, dual_g, step_g = mid["x_norm"], mid["dual_g"], mid["step_g"]
    err_g = jnp.where(mid["active_g"], relative_ratio(dist_g, x_norm),
                      jnp.where(dist_g == 0, 0.0, jnp.inf))
    valid_g = (jnp.isfinite(x_norm) & jnp.isfinite(dual_g) & jnp.isfinite(step_g)
               & (step_g > 0) & jnp.isfinite(dist_g))
    err_g = jnp.where(valid_g, err_g, jnp.inf)
    e_p = jnp.maximum(jnp.maximum(jnp.asarray(0.0, f64), mid["err1"]), err_g)
    ybar_g_norm = jnp.sqrt(sums[1])
    d_scale = jnp.maximum(jnp.maximum(jnp.sqrt(sums[2]), mid["cost_norm"]),
                          jnp.maximum(ybar_g_norm, FLOOR * mid["nu_ybar1"]))
    e_d = relative_ratio(jnp.sqrt(sums[3]), d_scale)
    finite = mid["finite"]
    e_p = jnp.where(finite & ~jnp.isnan(e_p), e_p, jnp.inf)
    e_d = jnp.where(finite & ~jnp.isnan(e_d), e_d, jnp.inf)
    return dict(residual_pass=(e_p <= tol) & (e_d <= tol), finite=finite,
                relative_primal_residual=e_p, relative_dual_residual=e_d,
                marginal_block_residual=mid["err1"], primal_block_residual=err_g,
                marginal_primal_scale=mid["scale1"], marginal_dual_scale=mid["dual1"],
                marginal_step=mid["step1"], plan_primal_scale=x_norm,
                plan_dual_scale=dual_g, plan_step=step_g,
                dual_residual_scale=d_scale, marginal_relative=mid["marginal_relative"])


#: Entries per row block of the resident check (float64 temporaries of about 128 MB each).
BLOCK_ENTRIES = 1 << 24


def row_block(rows, cols, entries=BLOCK_ENTRIES):
    """Rows per block, so that a block holds at most ``entries`` plan entries."""
    return max(1, min(rows, entries // max(cols, 1)))


def _over_row_blocks(fn, carry, x, c, mb):
    """``carry = fn(carry, xb, cb, i0)`` over the row blocks of x and c, in order.

    Full blocks of ``mb`` rows run in one loop and the remaining rows as one
    last block, so no float64 copy of the whole plan or cost is formed.
    """
    rows, cols = x.shape
    full, rest = rows // mb, rows % mb

    def body(k, carry):
        i0 = (k * mb).astype(jnp.int32)
        xb = lax.dynamic_slice(x, (i0, jnp.int32(0)), (mb, cols))
        cb = lax.dynamic_slice(c, (i0, jnp.int32(0)), (mb, cols))
        return fn(carry, xb, cb, i0)
    carry = lax.fori_loop(jnp.int32(0), jnp.int32(full), body, carry)
    if rest:
        carry = fn(carry, x[full * mb:], c[full * mb:], jnp.asarray(full * mb, jnp.int32))
    return carry


def dense_core(c, p, q, x, yr, yc, reg, alpha, nu, tol, block_entries=BLOCK_ENTRIES):
    """A resident plan in row blocks.  ``yr, yc`` are the OCS dual (minimization sign)."""
    yr = yr.astype(f64); yc = yc.astype(f64)
    mb = row_block(x.shape[0], x.shape[1], block_entries)
    acc = _over_row_blocks(lambda a, xb, cb, i0: first_block(a, xb, cb, yr, yc, alpha, i0),
                           init_first(p.shape[0]), x, c, mb)
    mid = middle(acc, p, q, yr, yc, reg, alpha, nu)
    sums = _over_row_blocks(
        lambda s, xb, cb, i0: second_block(s, xb, cb, yr, yc, mid["ybar_r"], mid["ybar_c"],
                                           mid["step_g"], mid["active_g"], mid["reg"], alpha, i0),
        init_second(), x, c, mb)
    return final(mid, sums, tol)


_dense = jax.jit(dense_core)


def _host_report(out, tol):
    report = {k: bool(v) if k in ("residual_pass", "finite") else float(v) for k, v in out.items()}
    report.update(accuracy_criterion="relative_residuals", tolerance=float(tol),
                  numerical_float64=True, exact_arithmetic=False)
    return report


def relative_residuals(cost, p, q, plan, row_potential, column_potential, regularization,
                       *, tol=TOLERANCE, marginal_scale=1.0):
    """e_p and e_d of a returned (plan, potentials) pair, as a host report.

    The potentials are the RETURNED maximizing ones; the OCS dual is their
    negative.  Scoped float64; the inputs are not modified.
    """
    nu = residual_norm(np.shape(p)[-1], np.shape(q)[-1])
    with jax.enable_x64():
        out = jax.device_get(_dense(
            jnp.asarray(cost), jnp.asarray(p), jnp.asarray(q), jnp.asarray(plan),
            -jnp.asarray(row_potential, f64), -jnp.asarray(column_potential, f64),
            np.float64(regularization), np.float64(marginal_scale), np.float64(nu),
            np.float64(tol)))
    return _host_report(out, tol)


def device_report(c, p, q, x, yr, yc, reg, tol=TOLERANCE):
    """The resident check on device arrays; ``yr, yc`` in the OCS (iteration) sign."""
    nu = residual_norm(np.shape(p)[-1], np.shape(q)[-1])
    with jax.enable_x64():
        out = jax.device_get(_dense(c, p, q, x, jnp.asarray(yr, f64), jnp.asarray(yc, f64),
                                    np.float64(reg), np.float64(1.0), np.float64(nu),
                                    np.float64(tol)))
    return _host_report(out, tol)


_batched = jax.jit(jax.vmap(dense_core, in_axes=(0, 0, 0, 0, 0, 0, None, None, None, None)))


def batch_reports(c, p, q, x, yr, yc, reg, tol=TOLERANCE):
    """One report per lane of a vectorized batch, in lane order."""
    nu = residual_norm(np.shape(p)[-1], np.shape(q)[-1])
    with jax.enable_x64():
        values = jax.device_get(_batched(c, p, q, x, jnp.asarray(yr, f64), jnp.asarray(yc, f64),
                                         np.float64(reg), np.float64(1.0), np.float64(nu),
                                         np.float64(tol)))
    lanes = int(np.shape(values["residual_pass"])[0])
    return [_host_report({k: v[i] for k, v in values.items()}, tol) for i in range(lanes)]


class BlockedResiduals:
    """The same residuals over row blocks supplied by a caller's sweep.

    ``sweep(fn)`` must call ``fn(i0, xb, cb)`` once for every row block in
    order, with float32 device blocks X[i0:i1] and C[i0:i1]; it is called
    twice.  Construct and call inside ``jax.enable_x64()``.
    """

    def __init__(self):
        # Accumulators are donated on a GPU; the CPU backend does not donate.
        donate = dict(donate_argnums=(0,)) if jax.default_backend() != "cpu" else {}
        self._first = jax.jit(first_block, **donate)
        self._middle = jax.jit(middle)
        self._second = jax.jit(second_block, **donate)
        self._final = jax.jit(final)

    def evaluate(self, sweep, p, q, yr, yc, reg, *, tol=TOLERANCE, marginal_scale=1.0):
        n = int(p.shape[0])
        yr = jnp.asarray(yr, f64); yc = jnp.asarray(yc, f64)
        alpha = jnp.asarray(marginal_scale, f64)
        state = dict(acc=init_first(n))

        def first(i0, xb, cb):
            state["acc"] = self._first(state["acc"], xb, cb, yr, yc, alpha, jnp.asarray(i0, jnp.int32))
            return state["acc"]
        sweep(first)
        nu = jnp.asarray(residual_norm(int(p.shape[0]), int(q.shape[0])), f64)
        mid = self._middle(state["acc"], p, q, yr, yc, jnp.asarray(reg, f64), alpha, nu)
        state["sums"] = init_second()

        def second(i0, xb, cb):
            state["sums"] = self._second(state["sums"], xb, cb, yr, yc, mid["ybar_r"], mid["ybar_c"],
                                         mid["step_g"], mid["active_g"], mid["reg"], alpha,
                                         jnp.asarray(i0, jnp.int32))
            return state["sums"]
        sweep(second)
        out = jax.device_get(self._final(mid, state["sums"], jnp.asarray(tol, f64)))
        return _host_report(out, tol)
