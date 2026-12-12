"""Finite decision budgets, ranking envelopes, confusion counts and paired inference."""

from functools import lru_cache
from math import comb, isfinite

import numpy as np

from .design import BUDGETS, DECISIONS


@lru_cache
def pass_table(n, k):
    if type(n) is not int or type(k) is not int or not (1 <= k <= n):
        raise ValueError("require 1 <= k <= number of iid decisions")
    den = comb(n, k)
    return np.array([(den - comb(n - c, k)) / den for c in range(n + 1)])


def discoveries(p, k=64):
    with np.errstate(divide="ignore"):
        return -np.expm1(k * np.log1p(-np.asarray(p, float)))


def covered(p):
    """For a binary64 input, D64 >= 1/2 iff 2 (den-num)^64 <= den^64."""
    p = np.asarray(p, float)
    result = p >= .010771986806024517
    return result


def grade_counts(valid, scores):
    if valid.dtype != bool or scores.shape != valid.shape or not np.isin(scores, [0, 1, 2]).all():
        raise ValueError("invalid grades or truth mask")
    accepted = scores > 0
    tp, fp = int((valid & accepted).sum()), int((~valid & accepted).sum())
    tn, fn = int((~valid & ~accepted).sum()), int((valid & ~accepted).sum())
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "fp_rate": fp / (tn + fp) if tn + fp else None,
            "fn_rate": fn / (tp + fn) if tp + fn else None,
            "accuracy": (tp + fn) / valid.size, "acceptance": (tp + fp) / valid.size,
            "gap": (fp - fn) / valid.size, "mean_grade": float(scores.mean())}


def rank_envelope(logits, states, mask):
    """Upper bound over all order-preserving decoders. Near ties favor the valid pair."""
    valid = (np.arange(16) % 8 == (states % 8)[..., None])
    values = logits[valid].reshape(*states.shape, 2)
    wrong = np.where(valid, -np.inf, logits)
    larger = (wrong[..., None] > values[..., None, :] + 1e-5).sum(-2)
    first, second = np.sort(larger, axis=-1).transpose(2, 0, 1)
    cap = np.maximum(1. / (1 + first), 2. / (2 + second))
    return np.where(mask, cap, 1.).prod(axis=1)


def alias_metrics(aliases, mask):
    ratios = aliases / aliases.sum(-1, keepdims=True)
    h = -(ratios * np.log(ratios)).sum(-1)
    total = (h * mask).sum(-1)
    lengths = mask.sum(-1)
    return total / lengths, np.exp(total - lengths * np.log(2.))


def spectrum(matrix):
    s = np.linalg.svd(matrix.astype(np.float64), compute_uv=False)
    if not np.isfinite(s).all():
        raise FloatingPointError("invalid singular spectrum")
    if not s.any():
        return s, 0.
    p = s[s > 0] / s.sum()
    return s, float(np.exp(-p @ np.log(p)))


def distinct_fraction(tokens, valid, lengths):
    result = np.zeros(len(tokens))
    for i, length in enumerate(lengths):
        y = tokens[i, valid[i], :length]
        if len(y):
            result[i] = len({row.tobytes() for row in y}) / len(y)
    return result


def quality(valid, p):
    count = valid.sum(axis=1)
    if valid.shape != (len(p), DECISIONS) or valid.dtype != bool:
        raise ValueError("expected 128 independent decisions per item")
    return {**{f"pass@{k}": pass_table(DECISIONS, k)[count] for k in BUDGETS},
            **{f"exact@{k}": discoveries(p, k) for k in BUDGETS},
            "coverage": covered(p).astype(float), "successes": count}


def paired(differences):
    if not differences or not all(map(isfinite, differences)):
        raise ValueError("empty or invalid pair set")
    n = len(differences)
    wins = sum(x > 0 for x in differences)
    return {"pairs": list(map(float, differences)), "mean": float(sum(differences) / n), "wins": int(wins),
            "p": sum(comb(n, k) for k in range(wins, n + 1)) / 2**n}


def holm(rows):
    running = 0.
    for i, row in enumerate(sorted(rows, key=lambda item: item["p"])):
        running = max(running, min(1., (len(rows) - i) * row["p"]))
        row["holm"] = running
        row["pass"] = bool(running <= .05 and row["mean"] > 0)


def density_adjustment(valid, p, q):
    """Log density ratio of selected programs to iid single draws, by validity class."""
    if np.any((p <= 0) | (p >= 1) | (q < 0) | (q > 1)):
        raise ValueError("unresolved path probability at floating-point boundary")
    with np.errstate(divide="ignore"):
        right = np.log(q) - np.log(p)
        wrong = np.log1p(-q) - np.log1p(-p)
    return np.where(valid, right[:, None], wrong[:, None])


@lru_cache
def overlaps(n, k):
    return tuple((r, comb(k, r) * comb(n - k, k - r) / comb(n, k))
                 for r in range(max(0, 2 * k - n), k + 1))


def pass_variance(p, n, k):
    """Conditional variance from the overlap between two uniform size-k subsets."""
    miss = 1. - p
    return sum(w * miss ** (2*k - r) * (1. - miss**r) for r, w in overlaps(n, k))


def numerators(successes, covered):
    """Integer numerators protect sign tests from ties at floating point saturation."""
    return {**{f"pass@{k}": sum(comb(DECISIONS, k) - comb(DECISIONS - int(c), k)
                                for c in successes) for k in BUDGETS},
            "coverage": int(covered.sum())}
