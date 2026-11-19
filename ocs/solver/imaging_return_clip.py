"""One guarded nonnegative-TV return candidate; never optimizer state.

Positive-part level clipping contracts each gradient difference and therefore
TV. Fidelity can increase, so evaluate the unchanged objective on both points.
The level is a fixed, state-only robust-tail heuristic, not a statistical claim.
"""
import math
import numpy as np


def propose(x):
    if x.dtype != np.float32 or x.ndim != 1 or x.size < 2:
        raise ValueError('flat float32 primal required')
    if not np.isfinite(x).all() or x.min() < 0:
        raise ValueError('finite nonnegative primal required')
    n = x.size
    ranks = (n//2, int(.99*(n-1)))
    work = np.partition(x, ranks)
    median, high = float(work[ranks[0]]), float(work[ranks[1]])
    del work
    level = np.float32(median + max(0., high-median)*math.sqrt(2*math.log(n))/2.3263478740408408)
    if not np.isfinite(level):
        raise ValueError('nonfinite clipping level')
    candidate = np.maximum(x-level, np.float32(0))
    return candidate, dict(level=float(level), median=median, high99=high,
                          policy='median_plus_universal_tail_from_99th_order_statistic')


def select(x, objective):
    candidate, meta = propose(x)
    before, after = objective(x), objective(candidate)
    keep = bool(after['feasible'] and math.isfinite(after['objective']) and
                after['objective'] < before['objective'])
    meta.update(before=before['objective'], after=after['objective'], selected=keep)
    return (candidate if keep else x), meta
