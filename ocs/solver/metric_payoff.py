"""Can a declared full metric pay for itself?  (tree_plain, 2026-11-14)

The full-class counterpart of the van der Sluis bound: for rows ``C_g`` of a
full group (with the column metric fixed), whitening the group's row second
moment ``G = C_g C_g^T`` makes its rows orthonormal, and whitening is within a
factor ``sqrt(q_B)`` of the best block-diagonal metric (paper, appendix
s-vds).  What the full class can add over the next class down is therefore
read off ``G`` itself:

* ``before``: the conditioning of the group's rows under the exact
  equilibration of the class the block supports natively,
  ``sqrt(cond(corr(G)))`` for a block that accepts a per-coordinate step
  (diagonal), ``sqrt(cond(G))`` for a coupled block (scalar).  Row
  equilibration makes the rows unit norm, and the condition number of the rows
  is the square root of that of their Gram.
* ``bound = before``: exact whitening brings the rows to conditioning 1, so no
  full metric improves the group's rows over the native class by more than
  this factor.  It depends on ``G`` alone.
* ``after``: the conditioning of the same rows under the constructed metric
  ``M``, ``sqrt(cond(M^1/2 G M^1/2))``.  It exceeds 1 because problem
  (e-metric-construct) carries the regularizer ``mu`` and the cap ``U`` and
  the run is finite.
* ``gain = before / after``: what the constructed metric achieves against the
  EXACT native equilibration.  The native class built by the same regularized
  program would not reach exact equilibration either, so ``gain`` is a low
  figure for the constructed metric's advantage; it is reported, not acted on.

The full metric pays, in wall time, when the iterations it saves outweigh what
a full-metric iteration costs over a native one.  With iterations taken
proportional to the conditioning, it cannot pay when ``bound`` is below the
per-iteration cost ratio, which the caller supplies as the threshold (measured
1.6 on the metric family and 1.5 to 7 on the second-order cone family of the
paper, falling as the cone grows).  That is the one-sided statement this
module makes: ``"cannot pay"`` below the threshold, ``"may pay"`` at or above
it.  It is a model, not a guarantee on iteration counts: the conditioning of
one group does not bound that of the whole scaled operator.  Everything here
is a k-by-k computation on the host in float64; ``K`` is reached only through
the products that formed ``G``.
"""
from __future__ import annotations

import math

import numpy as np

#: probes for the pooled second moment of a shared full group, drawn once at the
#: final metric with a fixed key (the run's own estimates used two per step)
PAYOFF_PROBES = 32
PAYOFF_SEED = 11
#: eigenvalues below this fraction of the largest count as zero (rank deficiency)
_RANK_FLOOR = 1e-12
CANNOT_PAY = "cannot pay"
MAY_PAY = "may pay"


def _rank(G):
    """Numerical rank of the positive semidefinite G."""
    w = np.linalg.eigvalsh(0.5 * (G + G.T))
    top = float(w[-1])
    if not math.isfinite(top) or top <= 0.0:
        return 0
    return int(np.sum(w > _RANK_FLOOR * top))


def _condition(S, rank):
    """Largest over the rank-th largest eigenvalue of the positive semidefinite S.

    ``rank`` is that of the group's moment ``G``.  A zero row of the group's
    operator (a cone coordinate that no row of ``K`` reaches) or a dependence
    among its rows leaves conditioning to measure only on the range of ``G``,
    and every metric maps that range to a space of the same dimension.
    """
    if rank <= 0:
        return math.inf
    w = np.linalg.eigvalsh(0.5 * (S + S.T))
    top, low = float(w[-1]), float(w[-rank])
    if not math.isfinite(top) or top <= 0.0 or low <= 0.0:
        return math.inf
    return top / low


def native_rows(G, comparator):
    """The row Gram after the native class's exact equilibration of the group."""
    if comparator == "scalar":
        return G
    if comparator == "diagonal":
        d = np.sqrt(np.clip(np.diag(G), 0.0, None))
        d = np.where(d > 0.0, d, 1.0)          # a zero row stays zero under any scaling
        return G / np.outer(d, d)
    raise ValueError("comparator must be 'scalar' or 'diagonal'")


def payoff_entry(G, M, comparator, threshold=None):
    """``{k, rank, comparator, before, bound, after, gain, threshold, predicted}`` for a group.

    ``G`` is the group's row second moment ``K_g T K_g^T`` (k by k), ``M`` the
    constructed metric for the group (k by k, symmetric positive definite),
    ``comparator`` the block's native class.  ``threshold`` (optional) is the
    per-iteration cost ratio against which ``bound`` is compared.
    """
    G = np.asarray(G, np.float64)
    M = np.asarray(M, np.float64)
    if G.ndim != 2 or M.shape != G.shape:
        raise ValueError(f"G and M must be the same k x k matrix shape, got {G.shape} and {M.shape}")
    k = int(G.shape[0])
    rank = _rank(G)
    before = math.sqrt(_condition(native_rows(G, comparator), rank))
    w, Q = np.linalg.eigh(0.5 * (M + M.T))
    if not np.all(np.isfinite(w)) or float(w[0]) <= 0.0:
        raise ValueError("the constructed metric is not positive definite")
    half = (Q * np.sqrt(w)) @ Q.T
    after = math.sqrt(_condition(half @ G @ half, rank))
    if math.isinf(before) and math.isinf(after):
        gain = 1.0
    elif math.isinf(after):
        gain = 0.0
    else:
        gain = before / after
    entry = {"k": k, "rank": rank, "comparator": comparator,
             "before": before, "bound": before, "after": after, "gain": gain,
             "threshold": None if threshold is None else float(threshold),
             "predicted": None}
    if threshold is not None:
        entry["predicted"] = MAY_PAY if before >= float(threshold) else CANNOT_PAY
    return entry


RULE = ("bound = sqrt(cond(native-equilibrated G)), G = K_g T K_g^T the group's row second moment: "
        "no full metric improves the group's row conditioning over the native class by more. A "
        "full group cannot pay when bound < the per-iteration cost ratio (metric_payoff). gain = "
        "bound / sqrt(cond(M^1/2 G M^1/2)) reports what the constructed metric reached. A model "
        "on the group's rows, not a bound on the iterations of the solve. Condition numbers are "
        "taken on the range of G (rank recorded).")
