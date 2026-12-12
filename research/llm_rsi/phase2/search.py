"""Selection under three dependent votes. All predictions condition on a fixed policy."""

from fractions import Fraction
from itertools import combinations
from numbers import Rational
from math import comb

import numpy as np


def triple_interval(singles, pairs):
    """Pair order 01, 02, 12. Require exact moments, e.g. Fraction(count, total)."""
    singles, pairs = tuple(singles), tuple(pairs)
    if not all(isinstance(x, Rational) for x in (*singles, *pairs)):
        raise TypeError("provide exact joint moments")
    a, b, c = map(Fraction, singles)
    ab, ac, bc = map(Fraction, pairs)
    low = max(0, ab+ac-a, ab+bc-b, ac+bc-c)
    high = min(ab, ac, bc, 1-a-b-c+ab+ac+bc)
    if low > high:
        raise ValueError("inconsistent vote moments")
    return low, high


def admission(singles, pairs, partial, unanimous=1):
    """Sharp interval when <2 passes are rejected, 2 and 3 have fixed coins."""
    if not isinstance(partial, Rational) or not isinstance(unanimous, Rational):
        raise TypeError("provide exact coins")
    if not 0 <= partial <= unanimous <= 1:
        raise ValueError("guard coins")
    pairs = tuple(pairs)
    ends = triple_interval(singles, pairs)
    a, b = [partial*sum(pairs)+(unanimous-3*partial)*t for t in ends]
    return min(a, b), max(a, b)


def binary_law(p, a, f, width):
    """First positive or first proposal on no positive, for iid candidates."""
    if type(width) is not int or width < 1 or any(not 0 <= x <= 1 for x in (p, a, f)):
        raise ValueError("rates")
    miss = 1-(p*a+(1-p)*f)
    reach = sum(miss**j for j in range(width))
    accept = 1-miss**width
    valid = p*a*reach+p*(1-a)*miss**(width-1)
    return accept, valid, (1-p)*f*reach


def hit(m, count, width):
    """All-subset estimate of the probability of any hit, one row per problem."""
    if type(m) is not int or type(width) is not int or not 1 <= width <= m:
        raise ValueError("sample size")
    count = np.asarray(count)
    if count.dtype.kind not in "iu" or (count < 0).any() or (count > m).any():
        raise ValueError("success count")
    total = comb(m, width)
    return np.array([(total-comb(m-j, width))/total for j in range(m+1)])[count]


def safe_ratio(x, y):
    # At an empty stratum the caller multiplies by zero.
    return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y != 0)


def first_estimate(valid, accepted, width):
    """Subset and tie-order average for binary selection with fallback."""
    if valid.ndim != 2 or valid.shape != accepted.shape or valid.dtype != bool or accepted.dtype != bool:
        raise ValueError("binary slates")
    m = valid.shape[1]
    passed = accepted.sum(1)
    true_passes = (valid & accepted).sum(1)
    a = hit(m, passed, width)
    correct = a*safe_ratio(true_passes, passed)
    fallback = (1-a)*safe_ratio(valid.sum(1)-true_passes, m-passed)
    return a, correct+fallback, a-correct


def rank_estimate(valid, scores, width):
    """Expected score and accuracy of a first-maximum selector over iid subsets."""
    if (valid.ndim != 2 or valid.shape != scores.shape or valid.dtype != bool
            or not np.isfinite(scores).all() or not 1 <= width <= valid.shape[1]):
        raise ValueError("ranked slates")
    m = valid.shape[1]
    # Reverse both the input and the sort to preserve first ties without negating unsigned scores.
    order = (m-1)-np.argsort(scores[:, ::-1], axis=1, kind="stable")[:, ::-1]
    weight = np.array([comb(m-j-1, width-1)/comb(m, width) for j in range(m)])
    return tuple(np.take_along_axis(a, order, 1) @ weight for a in (scores, valid))


def report_votes(votes, valid):
    """Pooled error correlations within class. Null when either margin is constant."""
    if (votes.shape != (*valid.shape, 3) or votes.dtype != bool or valid.dtype != bool):
        raise ValueError("three votes")
    result = {}
    for label, take in (("false_positive", ~valid), ("false_negative", valid)):
        error = votes[take] if label == "false_positive" else ~votes[take]
        if not len(error):
            result[label] = {"n": 0}
            continue
        pairs = [(error[:, a] & error[:, b]).sum() for a, b in combinations(range(3), 2)]
        counts = error.sum(0)
        correlation = []
        n = len(error)
        for k, (a, b) in zip(pairs, combinations(range(3), 2), strict=True):
            i, j = int(counts[a]), int(counts[b])
            denom = (i*(n-i)*j*(n-j))**.5
            correlation.append(None if denom == 0 else (int(k)*n-i*j)/denom)
        result[label] = dict(n=n, errors=counts.tolist(), pairs=list(map(int, pairs)),
                             triple=int(error.all(1).sum()), correlation=correlation)
    return result
