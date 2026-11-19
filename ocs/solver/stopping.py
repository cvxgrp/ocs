"""Operator-only stopping evaluated at a primal-dual point.

``iterate`` and ``data`` retain the historical fixed-point normalizations.
``relative`` measures the proximal graph mismatch in the original primal
units and stationarity in gradient units. Its feasibility denominator excludes
the dual multiplier, so increasing a multiplier cannot hide a violated
constraint. All modes share their evaluator with certificate reporting.

These are numerical optimality residuals, not bounds on objective error for an
arbitrary convex function. Relative mode is supplemented by domain and gap
checks by the compiler when the block contracts support them.
"""
from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from ..prox.base import _Scaled
from ..prox.library import GroupL2, L1, L2, Pinball, SumSquares, Zero
from .domain_checks import _indicator
from .._operands import set_window


NORMS = ("iterate", "data", "relative")

#: The relative floor of the criterion e-stop-res: the term-based scales are
#: kept, and held at or above this fraction of the operator-norm scale.
FLOOR = 0.1


def stable_norm(value):
    """Euclidean norm without squaring the original float32 magnitudes."""
    scale = jnp.max(jnp.abs(value), initial=0.0)
    divisor = jnp.where(scale > 0, scale, 1.0)
    return scale * jnp.linalg.norm(value / divisor)


def relative_ratio(numerator, denominator):
    """Pure relative ratio, with 0/0 = 0 and nonzero/0 = infinity.

    There is no additive unit floor. Homogeneous zero-data problems may need
    exact zeros; callers must not silently weaken this with an absolute unit.
    Nonfinite arithmetic never passes a stopping test.
    """
    valid = jnp.isfinite(numerator) & jnp.isfinite(denominator)
    ratio = numerator / jnp.where(denominator > 0, denominator, 1.0)
    ratio = jnp.where(denominator > 0, ratio,
                      jnp.where(numerator == 0, 0.0, jnp.inf))
    return jnp.where(valid, ratio, jnp.inf)


def make_dual_repair(matvec, smooth_terms=(), offset_index=0):
    """Recover smooth dual blocks from x; the solver returns this same dual."""
    smooth = tuple((int(a), int(b), g) for a, b, g in smooth_terms)

    def repair(x, y, data):
        if not smooth:
            return y
        supplied_finite = jnp.all(jnp.isfinite(y))
        original = y
        s = matvec(x) + data[offset_index]
        for a, b, grad in smooth:
            y = set_window(y, a, b, grad(s[a:b]))
        return jnp.where(supplied_finite, y, original)

    return repair


def _balanced_graph(block, point, dual, scale, dual_scale=None):
    """Direct prox graph test, with a certificate metric independent of PDHG.

    For positive primal/dual scales, t=P/Y transforms as a^2/gamma under
    f'(u)=gamma*f(u/a), point'=a*point, dual'=gamma*dual/a.
    With a zero scale, a fallback metric is used only for exact membership:
    zero displacement passes; every nonzero displacement reports infinity.
    """
    yn = stable_norm(dual) if dual_scale is None else dual_scale
    active = (scale > 0) & (yn > 0)
    step = jnp.where(active, scale / jnp.where(yn > 0, yn, 1.0), 1.0)
    projected = block.prox(point + step * dual, step)
    distance = stable_norm(point - projected)
    error = jnp.where(active, relative_ratio(distance, scale),
                      jnp.where(distance == 0, 0.0, jnp.inf))
    valid = (jnp.isfinite(scale) & jnp.isfinite(yn)
             & jnp.isfinite(step) & (step > 0)
             & jnp.isfinite(distance))
    error = jnp.where(valid, error, jnp.inf)
    return error, step, active


def make_relative_components(matvec, rmatvec, g_block, blocks, slices,
                             adjoint_with_scale=None, cone_reference_scales=None,
                             zero_offsets=None, zero_cost=False):
    """Numerical KKT checks defined by the problem and supplied point alone.

    No iteration metric, equilibration, or progress history enters this
    evaluator. Nonsmooth graph checks evaluate primal proxes directly to avoid
    cancellation in y-prox_fstar(y). Smooth blocks use their gradient equation.
    Data reference subgradients transform in the same units as the supplied
    dual; nonsmooth references use the same balanced certificate step.
    """
    spans = tuple(slices)
    # Compiler-supplied structural facts only. A supplied callback returning
    # numerical zeros must retain the ordinary norm and finite checks.
    has_structural_facts = zero_offsets is not None or zero_cost
    zero_offsets = ((False,) * len(spans) if zero_offsets is None
                    else tuple(zero_offsets))
    if len(zero_offsets) != len(spans):
        raise ValueError("one structural-zero flag is required per dual block")
    if type(g_block) is Zero:
        g_block = None

    def pullback(y):
        if adjoint_with_scale is not None:
            return adjoint_with_scale(y)
        value = rmatvec(y)
        return value, stable_norm(value)

    def components(x, y, data):
        l, c = data
        cone_scales, objective_reference = (cone_reference_scales(data)
            if cone_reference_scales is not None else (None, None))
        kx = matvec(x)
        kty, pullback_scale = pullback(y)
        reference = jnp.zeros_like(y)
        rd = jnp.asarray(0.0, x.dtype)
        for i, (blk, (a, b)) in enumerate(zip(blocks, spans)):
            s, yi, li = kx[a:b] + l[a:b], y[a:b], l[a:b]
            li_norm = jnp.asarray(0.0, li.dtype) if zero_offsets[i] else stable_norm(li)
            grad = getattr(blk, "smooth_grad", None)
            if grad is not None:
                current, anchor = grad(s), grad(li)
                scale = jnp.maximum(stable_norm(yi), jnp.maximum(
                    stable_norm(current), stable_norm(anchor)))
                error = relative_ratio(stable_norm(yi - current), scale)
            else:
                scale = jnp.maximum(stable_norm(kx[a:b]), li_norm)
                dual_scale = stable_norm(yi)
                if cone_scales is not None:
                    scale = jnp.maximum(scale, cone_scales[i][0])
                    dual_scale = jnp.maximum(dual_scale, cone_scales[i][1])
                error, step, active = _balanced_graph(blk, s, yi, scale, dual_scale)
                if _indicator(blk) is not None:
                    # Zero is a normal at every point of a convex set. With
                    # y=0, projection gives witness (z,0), with no dual error.
                    projected = blk.prox(s, jnp.asarray(1.0, s.dtype))
                    feasibility = relative_ratio(stable_norm(s - projected), scale)
                    error = jnp.where(stable_norm(yi) == 0, feasibility, error)
                anchor = jnp.where(active, (li - blk.prox(li, step)) / step, 0.0)
            reference = set_window(reference, a, b, anchor)
            rd = jnp.maximum(rd, error)

        q = kty + c
        _ref, reference_scale = pullback(reference)
        cost_norm = jnp.asarray(0.0, c.dtype) if zero_cost else stable_norm(c)
        stationarity_scale = jnp.maximum(jnp.maximum(pullback_scale, reference_scale),
                                          cost_norm)
        grad_g = getattr(g_block, "smooth_grad", None)
        if g_block is not None and grad_g is None:
            # Implicit identity-block dual is -q; its graph is the remaining
            # KKT equation when a primal term is routed out of the dual stack.
            rp, _step, _active = _balanced_graph(
                g_block, x, -q, stable_norm(x), stationarity_scale)
            if _indicator(g_block) is not None:
                projected = g_block.prox(x, jnp.asarray(1.0, x.dtype))
                feasibility = relative_ratio(stable_norm(x - projected), stable_norm(x))
                rp = jnp.where(stable_norm(q) == 0, feasibility, rp)
        else:
            gx = jnp.zeros_like(x) if grad_g is None else grad_g(x)
            g0 = jnp.zeros_like(x) if grad_g is None else grad_g(jnp.zeros_like(x))
            scale = jnp.maximum(stationarity_scale, jnp.maximum(
                stable_norm(gx), stable_norm(g0)))
            rp = relative_ratio(stable_norm(q + gx), scale)
        if has_structural_facts:
            offsets_finite = jnp.asarray(True)
            for absent, (a, b) in zip(zero_offsets, spans):
                if not absent:
                    offsets_finite &= jnp.all(jnp.isfinite(l[a:b]))
        else:
            offsets_finite = jnp.all(jnp.isfinite(l))
        cost_finite = jnp.asarray(True) if zero_cost else jnp.all(jnp.isfinite(c))
        finite = (jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(y))
                  & offsets_finite & cost_finite & jnp.isfinite(stationarity_scale))
        result = {
            "r_primal": jnp.where(finite & ~jnp.isnan(rp), rp, jnp.inf),
            "r_dual": jnp.where(finite & ~jnp.isnan(rd), rd, jnp.inf),
            "_stationarity_scale": stationarity_scale,
        }
        if cone_scales is not None:
            result["_cone_reference_scales"] = cone_scales
            result["_objective_reference"] = objective_reference
        return result

    return components


def _exact_pair(block, point, dual, scale, dual_scale):
    """One prox at the data-scaled step: an exact subgradient pair of ``block``.

    With t = scale/dual_scale, zbar = prox_{t f}(point + t dual) and
    ybar = dual + (point - zbar)/t satisfy ybar in df(zbar) exactly.  Returns
    (||point - zbar|| / scale, zbar, ybar).  With a zero scale the unit step
    tests exact membership only: zero displacement passes with ybar = dual,
    any other displacement reports infinity.
    """
    active = (scale > 0) & (dual_scale > 0)
    step = jnp.where(active, scale / jnp.where(dual_scale > 0, dual_scale, 1.0), 1.0)
    zbar = block.prox(point + step * dual, step)
    distance = stable_norm(point - zbar)
    ybar = jnp.where(active, dual + (point - zbar) / step, dual)
    error = jnp.where(active, relative_ratio(distance, scale),
                      jnp.where(distance == 0, 0.0, jnp.inf))
    valid = (jnp.isfinite(scale) & jnp.isfinite(dual_scale)
             & jnp.isfinite(step) & (step > 0) & jnp.isfinite(distance))
    return jnp.where(valid, error, jnp.inf), zbar, ybar


def _exact_pair_reformed(block, point, dual_of, operand, scale, dual_scale):
    """``_exact_pair(block, point, dual_of(operand), scale, dual_scale)``, with
    the dual formed twice (memory, from tree_wedge2, 2026-10-31).

    The dual of the primal block is primal-sized.  It is formed once for the
    prox argument and once more after the prox, each time from an operand that
    an optimization barrier separates from its other uses, so no primal-sized
    dual is held across the prox.  The operations and values are those of
    ``_exact_pair``.
    """
    active = (scale > 0) & (dual_scale > 0)
    step = jnp.where(active, scale / jnp.where(dual_scale > 0, dual_scale, 1.0), 1.0)
    early = lax.optimization_barrier((operand, step))[0]
    zbar = block.prox(point + step * dual_of(early), step)
    late, zbar = lax.optimization_barrier((operand, zbar))
    dual = dual_of(late)
    distance = stable_norm(point - zbar)
    ybar = jnp.where(active, dual + (point - zbar) / step, dual)
    error = jnp.where(active, relative_ratio(distance, scale),
                      jnp.where(distance == 0, 0.0, jnp.inf))
    valid = (jnp.isfinite(scale) & jnp.isfinite(dual_scale)
             & jnp.isfinite(step) & (step > 0) & jnp.isfinite(distance))
    return jnp.where(valid, error, jnp.inf), zbar, ybar


def _minimizer_of(block):
    """A function giving the minimizer of ``block`` nearest a point, or None if unknown."""
    base = block
    while type(base) is _Scaled:
        base = base.base
    if _indicator(base) is not None:
        return lambda point: base.prox(point, jnp.asarray(1.0, point.dtype))
    if type(base) is Zero:
        return lambda point: point
    if type(base) in (SumSquares, L1, L2, GroupL2, Pinball):
        return jnp.zeros_like
    return None


def _domain_test(block):
    """The domain test of a block with an open domain, or None.

    A block declares one as ``in_domain(z)`` (the log utility, whose domain is
    the open positive orthant).  dom(c f) = dom f for c > 0, so a positive
    scaling keeps its base's test.  Other wrappers change the domain, and a
    block without the method has no test.
    """
    base = block
    while type(base) is _Scaled:
        base = base.base
    return getattr(base, "in_domain", None)


def make_pair_residual_components(matvec, rmatvec, g_block, blocks, slices,
                                  adjoint_with_scale=None, cone_reference_scales=None,
                                  zero_offsets=None, zero_cost=False,
                                  block_norms=None):
    """Relative primal and dual residuals of one exact subgradient pair.

    The criterion of Boyd's description: each block's proximal operator, at a
    step set by the point and the data, gives a pair (zbar_i, ybar_i) with
    ybar_i in df_i(zbar_i) exactly; the primal residual is K x + b - zbar and
    the dual residual is sum_i K_i^T ybar_i, with the SAME ybar.  Both are
    relative, and both depend on the supplied (x, y) and the data alone.  With
    nu_i = ||K_i||_2 from ``block_norms``, the primal block's nu being 1, and
    theta = ``FLOOR``:

        C = max_i nu_i ||y_i||,   Y_i = max(||y_i||, theta C / nu_i),   t_i = P_i / Y_i,
        e_p = max_i ||s_i - zbar_i|| / P_i,     P_i = max(||K_i x||, ||b_i||),
        D = max(max_i ||K_i^T ybar_i||, theta max_i nu_i ||ybar_i||),
        e_d = ||sum_i K_i^T ybar_i|| / D,

    the maxima running over every block, the linear cost (nu = ||c||, y = 1) and
    the primal block included, whose dual is the reconstruction -(K^T y + c).
    These are the term-based scales held at a floor that scales with the problem.
    Where the floor is not active the norms nu_i do not enter.  A smooth block's
    exact pair is (s_i, grad f_i(s_i)).  An indicator block with y_i = 0 uses the
    projection of s_i and ybar_i = 0.

    The zero pair is the second exact pair.  Where every f_i attains its minimum
    at a known point and c = 0, (Pi_i(s_i), 0) with Pi_i the projection onto
    argmin f_i has dual residual 0, and its primal residual is reported when it
    is the smaller of the two.  On least squares these are the two tests
    ||K^T s|| <= eps theta ||K|| ||s|| and ||s|| <= eps max(||K x||, ||b||).

    No iteration metric, equilibration, or history enters.  ``block_norms=None``
    keeps the former scales, Y_i = ||y_i|| and D = max_i ||K_i^T ybar_i||, for
    tests that pin them; they do not tend to zero residual when the optimal dual
    of a whole block is zero or a single term forms the dual residual.

    The domain test: a block with an open domain declares ``in_domain`` (the
    log utility).  When its argument s_i, or x for the primal block, lies
    outside dom f_i, e_p is +inf, so a returned point always has a finite
    objective.  The test can only reject a pair: inside every domain each
    field is the one computed without it.
    """
    spans = tuple(slices)
    has_structural_facts = zero_offsets is not None or zero_cost
    zero_offsets = ((False,) * len(spans) if zero_offsets is None
                    else tuple(zero_offsets))
    if len(zero_offsets) != len(spans):
        raise ValueError("one structural-zero flag is required per dual block")
    if type(g_block) is Zero:
        g_block = None
    if block_norms is not None and len(block_norms) != len(spans):
        raise ValueError("one operator norm is required per dual block")
    domain_tests = tuple(_domain_test(blk) for blk in blocks)
    g_domain_test = _domain_test(g_block) if g_block is not None else None
    minimizers = None
    if block_norms is not None:
        found = tuple(_minimizer_of(blk) for blk in blocks)
        found_g = _minimizer_of(g_block) if g_block is not None else None
        if all(m is not None for m in found) and (g_block is None or found_g is not None):
            minimizers = (found, found_g)

    def pullback(y):
        if adjoint_with_scale is not None:
            return adjoint_with_scale(y)
        value = rmatvec(y)
        return value, stable_norm(value)

    def components(x, y, data):
        l, c = data
        cone_scales, objective_reference = (cone_reference_scales(data)
            if cone_reference_scales is not None else (None, None))
        kx = matvec(x)
        kty, pullback_scale = pullback(y)
        ybar = jnp.zeros_like(y)
        reference = jnp.zeros_like(y)
        e_p = jnp.asarray(0.0, x.dtype)
        inside = jnp.asarray(True)
        grad_g = getattr(g_block, "smooth_grad", None)
        if block_norms is not None:
            # C = max_i nu_i ||y_i||, the linear cost and the primal block included.
            step_scale = jnp.asarray(0.0, y.dtype) if zero_cost else stable_norm(c)
            for nu, (a, b) in zip(block_norms, spans):
                step_scale = jnp.maximum(step_scale, nu * stable_norm(y[a:b]))
            if g_block is not None:
                step_scale = jnp.maximum(step_scale, stable_norm(
                    grad_g(x) if grad_g is not None else kty + c))
        for i, (blk, (a, b)) in enumerate(zip(blocks, spans)):
            s, yi, li = kx[a:b] + l[a:b], y[a:b], l[a:b]
            li_norm = jnp.asarray(0.0, li.dtype) if zero_offsets[i] else stable_norm(li)
            if domain_tests[i] is not None:
                inside = inside & domain_tests[i](s)
            grad = getattr(blk, "smooth_grad", None)
            if grad is not None:
                ybar = set_window(ybar, a, b, grad(s))
                reference = set_window(reference, a, b, grad(li))
                continue
            scale = jnp.maximum(stable_norm(kx[a:b]), li_norm)
            dual_scale = stable_norm(yi)
            if block_norms is not None and block_norms[i] > 0:
                dual_scale = jnp.maximum(dual_scale, FLOOR * step_scale / block_norms[i])
            if cone_scales is not None:
                scale = jnp.maximum(scale, cone_scales[i][0])
                dual_scale = jnp.maximum(dual_scale, cone_scales[i][1])
            error, zbar, ybar_i = _exact_pair(blk, s, yi, scale, dual_scale)
            if _indicator(blk) is not None:
                # Zero is a normal at every point of a convex set: with y_i = 0
                # the projection gives the exact pair (Pi(s), 0).
                projected = blk.prox(s, jnp.asarray(1.0, s.dtype))
                feasibility = relative_ratio(stable_norm(s - projected), scale)
                zero_dual = stable_norm(yi) == 0
                error = jnp.where(zero_dual, feasibility, error)
                ybar_i = jnp.where(zero_dual, jnp.zeros_like(yi), ybar_i)
            # Data reference subgradients, used only by the domain guards'
            # stationarity scale, exactly as in make_relative_components.
            ref_step = jnp.where((scale > 0) & (dual_scale > 0),
                                 scale / jnp.where(dual_scale > 0, dual_scale, 1.0), 1.0)
            anchor = jnp.where((scale > 0) & (dual_scale > 0),
                               (li - blk.prox(li, ref_step)) / ref_step, 0.0)
            reference = set_window(reference, a, b, anchor)
            ybar = set_window(ybar, a, b, ybar_i)
            e_p = jnp.maximum(e_p, error)

        cost_norm = jnp.asarray(0.0, c.dtype) if zero_cost else stable_norm(c)
        _ref, reference_scale = pullback(reference)
        stationarity_scale = jnp.maximum(jnp.maximum(pullback_scale, reference_scale),
                                          cost_norm)
        # The floor terms of D need only ybar (dual-sized); max is exact, so
        # the order in which D's terms are joined does not change its value.
        d_scale = cost_norm
        if block_norms is not None:
            for nu, (a, b) in zip(block_norms, spans):
                d_scale = jnp.maximum(d_scale, FLOOR * nu * stable_norm(ybar[a:b]))
        if g_block is not None and grad_g is None and _indicator(g_block) is None:
            # The primal block (K = I, b = 0) without a zero-dual case: the
            # values of the branch below, evaluated in another order.  Its dual
            # -(K^T y + c) is formed for the prox and again after it, and
            # K^T ybar only after it, so no primal-sized product is held
            # across the prox (memory, from tree_wedge2, 2026-10-31).
            g_dual_scale = jnp.maximum(pullback_scale, cost_norm)
            if block_norms is not None:
                g_dual_scale = jnp.maximum(g_dual_scale, FLOOR * step_scale)
            error, zbar, ybar_g = _exact_pair_reformed(
                g_block, x, lambda v: -(pullback(v)[0] + c), y, stable_norm(x),
                g_dual_scale)
            ybar_late = lax.optimization_barrier((ybar, zbar))[0]
            ktybar, dual_scale_sum = pullback(ybar_late)
            total = (ktybar + c) + ybar_g
            d_scale = jnp.maximum(jnp.maximum(dual_scale_sum, d_scale),
                                  stable_norm(ybar_g))
            e_p = jnp.maximum(e_p, error)
        else:
            ktybar, dual_scale_sum = pullback(ybar)
            total = ktybar + c
            d_scale = jnp.maximum(dual_scale_sum, d_scale)
        if g_block is not None and grad_g is None and _indicator(g_block) is not None:
            # The primal block (K = I, b = 0): its dual is the reconstruction
            # -(K^T y + c), and its exact pair joins both residuals.
            y_g = -(kty + c)
            g_dual_scale = jnp.maximum(pullback_scale, cost_norm)
            if block_norms is not None:
                g_dual_scale = jnp.maximum(g_dual_scale, FLOOR * step_scale)
            error, zbar, ybar_g = _exact_pair(g_block, x, y_g, stable_norm(x), g_dual_scale)
            projected = g_block.prox(x, jnp.asarray(1.0, x.dtype))
            feasibility = relative_ratio(stable_norm(x - projected), stable_norm(x))
            zero_dual = stable_norm(y_g) == 0
            error = jnp.where(zero_dual, feasibility, error)
            ybar_g = jnp.where(zero_dual, jnp.zeros_like(y_g), ybar_g)
            e_p = jnp.maximum(e_p, error)
            total = total + ybar_g
            d_scale = jnp.maximum(d_scale, stable_norm(ybar_g))
        elif grad_g is not None:
            gx = grad_g(x)
            total = total + gx
            d_scale = jnp.maximum(d_scale, stable_norm(gx))
        e_d = relative_ratio(stable_norm(total), d_scale)
        if minimizers is not None:
            # The zero pair: every block within tolerance of a minimizer of its
            # function, where (Pi(s_i), 0) is exact and the dual residual is 0.
            found, found_g = minimizers
            e_zero = jnp.asarray(0.0, x.dtype)
            for i, (minimizer, (a, b)) in enumerate(zip(found, spans)):
                s = kx[a:b] + l[a:b]
                li_norm = (jnp.asarray(0.0, s.dtype) if zero_offsets[i]
                           else stable_norm(l[a:b]))
                e_zero = jnp.maximum(e_zero, relative_ratio(
                    stable_norm(s - minimizer(s)),
                    jnp.maximum(stable_norm(kx[a:b]), li_norm)))
            if found_g is not None:
                e_zero = jnp.maximum(e_zero, relative_ratio(
                    stable_norm(x - found_g(x)), stable_norm(x)))
            if not zero_cost:
                e_zero = jnp.where(jnp.all(c == 0), e_zero, jnp.inf)
            use_zero = e_zero <= jnp.maximum(e_p, e_d)
            e_p = jnp.where(use_zero, e_zero, e_p)
            e_d = jnp.where(use_zero, jnp.zeros_like(e_d), e_d)
        if g_domain_test is not None:
            inside = inside & g_domain_test(x)
        if g_domain_test is not None or any(t is not None for t in domain_tests):
            # The domain test rejects a pair whose argument of an open-domain
            # block lies outside its domain; it changes nothing inside.
            e_p = jnp.where(inside, e_p, jnp.inf)
        if has_structural_facts:
            offsets_finite = jnp.asarray(True)
            for absent, (a, b) in zip(zero_offsets, spans):
                if not absent:
                    offsets_finite &= jnp.all(jnp.isfinite(l[a:b]))
        else:
            offsets_finite = jnp.all(jnp.isfinite(l))
        cost_finite = jnp.asarray(True) if zero_cost else jnp.all(jnp.isfinite(c))
        finite = (jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(y))
                  & offsets_finite & cost_finite & jnp.isfinite(stationarity_scale))
        result = {
            "r_primal": jnp.where(finite & ~jnp.isnan(e_p), e_p, jnp.inf),
            "r_dual": jnp.where(finite & ~jnp.isnan(e_d), e_d, jnp.inf),
            "_stationarity_scale": stationarity_scale,
        }
        if block_norms is not None:
            # The domain guards hold their dual scales at the floor of the step.
            result["_block_dual_scales"] = tuple(
                FLOOR * step_scale / nu if nu > 0 else jnp.zeros_like(step_scale)
                for nu in block_norms)
        if cone_scales is not None:
            result["_cone_reference_scales"] = cone_scales
            result["_objective_reference"] = objective_reference
        return result

    return components


def make_residual_components(matvec, rmatvec, prox_primal, prox_dual,
                             tau, sigma, *, norm="iterate", slices=(),
                             smooth_terms=(), offset_index=0, primal_grad=None):
    """Return the shared residual dictionary for the supplied (x, y).

    This function never replaces y. A solve may recover smooth dual blocks
    before calling it, but certificate(x, y) always checks the actual pair.
    This factory retains historical iterate/data modes only. The relative
    contract is built by make_relative_components and receives no solver steps.
    """
    if norm not in ("iterate", "data"):
        raise ValueError("use make_relative_components for step-independent relative stopping")

    def components(x, y, data):
        l, c = data[offset_index], data[1 - offset_index]
        Kx = matvec(x)
        KTy = rmatvec(y)
        xp = prox_primal(x - tau * KTy, tau, data)
        yp = prox_dual(y + sigma * Kx, sigma, data)
        dx, dy = x - xp, y - yp
        if norm == "iterate":
            rp = stable_norm(dx) / (1.0 + stable_norm(x))
            rd = stable_norm(dy) / (1.0 + stable_norm(y))
        elif norm == "data":
            dp = (stable_norm(x) + stable_norm(tau * KTy)
                  + stable_norm(tau * c))
            dd = (stable_norm(y) + stable_norm(sigma * Kx)
                  + stable_norm(sigma * l))
            rp = relative_ratio(stable_norm(dx), dp)
            rd = relative_ratio(stable_norm(dy), dd)
        finite = (jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(y))
                  & jnp.all(jnp.isfinite(l)) & jnp.all(jnp.isfinite(c)))
        rp = jnp.where(finite & jnp.isfinite(rp), rp, jnp.inf)
        rd = jnp.where(finite & jnp.isfinite(rd), rd, jnp.inf)
        return {"r_primal": rp, "r_dual": rd}

    return components


def make_residual(matvec, rmatvec, prox_primal, prox_dual, tau, sigma,
                  smooth_terms=(), offset_index=0, norm="iterate", slices=()):
    components = make_residual_components(
        matvec, rmatvec, prox_primal, prox_dual, tau, sigma, norm=norm,
        slices=slices, smooth_terms=smooth_terms, offset_index=offset_index)
    repair = make_dual_repair(matvec, smooth_terms, offset_index)

    def residual(x, y, data):
        values = components(x, repair(x, y, data), data)
        return jnp.maximum(values["r_primal"], values["r_dual"])

    return residual


def make_residual_param(matvec, rmatvec, prox_primal, prox_dual,
                        smooth_terms=(), offset_index=0, norm="iterate", slices=()):
    """The same evaluator with runtime metrics for experimental online runs."""
    if norm not in NORMS:
        raise ValueError(f"residual_norm must be one of {NORMS}, got {norm!r}")

    def residual(x, y, data, tau, sigma):
        evaluate = make_residual(matvec, rmatvec, prox_primal, prox_dual,
                                  tau, sigma, smooth_terms=smooth_terms,
                                  offset_index=offset_index, norm=norm, slices=slices)
        return evaluate(x, y, data)

    return residual
