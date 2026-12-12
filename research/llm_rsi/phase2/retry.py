"""Exact retry ratios and matched search. No oracle or training access."""

from fractions import Fraction
from functools import lru_cache
from math import comb

import numpy as np

from . import design as d
from . import protocol as p
from .runtime import rng


@lru_cache(maxsize=128)
def numerators(m, k):
    if type(m) is not int or type(k) is not int or not 1 <= k <= m:
        raise ValueError("retry width")
    total = comb(m, k)
    return total, tuple(total-comb(m-j, k) for j in range(m+1))


def retry(m, counts, k):
    """One exact mean. Do not turn a near-saturated rate into a tie before testing."""
    den, table = numerators(m, k)
    counts = np.asarray(counts)
    if (counts.dtype.kind not in "iu" or not counts.size
            or counts.min() < 0 or counts.max() > m):
        raise ValueError("invalid hit counts")
    freq = np.bincount(counts.ravel().astype(np.int64))
    return Fraction(sum(int(c)*v for c, v in zip(freq, table)), counts.size*den)


def attempts(hits, greedy):
    if hits.ndim != 2 or hits.dtype != bool or greedy.shape != hits.shape[:1] or greedy.dtype != bool:
        raise ValueError("program correctness flags")
    c = hits.sum(1)
    metrics = {f"pass{k}": retry(hits.shape[1], c, k) for k in p.K}
    metrics["coverage"] = Fraction(int((c >= 2).sum()), len(c))
    metrics["greedy"] = Fraction(int(greedy.sum()), len(c))
    return metrics


def winners(orders, width, rank_scores, admit, correct):
    """One permutation, disjoint groups. Return source indices and the abstention flags."""
    n, pool = orders.shape
    if (type(width) is not int or not 1 <= width <= pool or admit.dtype != bool
            or correct.dtype != bool or rank_scores.shape != correct.shape
            or correct.shape != admit.shape or orders.shape != admit.shape):
        raise ValueError("frozen pool layout")
    groups = orders[:, :pool//width*width].reshape(n, -1, width)
    rows = np.arange(n)[:, None, None]
    graded = rank_scores[rows, groups]
    guard = admit[rows, groups]

    def select(score):
        return np.take_along_axis(groups, score.argmax(2, keepdims=True), axis=2)[:, :, 0]

    # First argmax on all False implements the predeclared fallback.
    return select(graded), select(guard), guard.any(2), correct[rows, groups].any(2)


def services(seed, rank_scores, admit, correct):
    """Use 32 fixed, truth-independent random reorderings. Cells share draws, never seed votes."""
    if (rank_scores.shape != (d.HOLDOUT, d.POOL) or not np.isfinite(rank_scores).all()
            or admit.shape != rank_scores.shape or correct.shape != rank_scores.shape):
        raise ValueError("unexpected search pool")
    base = np.broadcast_to(np.arange(d.POOL, dtype=np.int32), rank_scores.shape)
    rows = np.arange(d.HOLDOUT)[:, None]
    evidence, summary, exact = {}, {}, {}
    for g in p.HISTORY:
        for k in p.K:
            stream = rng("serving-permutations", seed, g, k)
            n = d.search_width(g, k)
            m = d.POOL//n
            if m < 2*k or (2*d.HOLDOUT*k*(n-1) != 3*d.SUPERVISED*g):
                raise ArithmeticError("deployment exposure")
            records = []
            for _ in range(32):
                order = stream.permuted(base, axis=1)
                rank, guard, accepted, ceiling = winners(order, n, rank_scores, admit, correct)
                a, b = correct[rows, rank], correct[rows, guard]
                records.append(np.stack([col.sum(1) for col in
                                         (a, b, ceiling, accepted, accepted & ~b)]))
            rates = np.stack(records).astype(np.uint16)
            key = f"g{g}_k{k}"
            evidence[key] = rates
            cell = dict(width=n, groups=m, k=k, trials_per_problem=n*k,
                        accept=float(rates[:, 3].mean()/m),
                        wrong_admitted=float(rates[:, 4].mean()/m))
            for i, arm in enumerate((*p.DEPLOYMENTS, "privileged")):
                answer = retry(m, rates[:, i], k)
                exact.setdefault(f"{arm}/{g}", {})[f"pass{k}"] = answer
                cell[arm] = float(answer)
                cell[arm+"_accuracy"] = float(rates[:, i].mean()/m)
            summary[key] = cell
    return exact, summary, evidence
