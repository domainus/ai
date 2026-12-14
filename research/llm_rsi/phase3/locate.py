"""Isolate an unknown change point with fixed batches of ordered threshold tests."""

from fractions import Fraction as Q
from math import lcm, prod

import numpy as np


def budget(length, batches):
    """Cuts in the equivalent ordered partition. A batch is simultaneous."""
    batches = tuple(batches)
    if (type(length) is not int or length < 1
            or any(type(b) is not int or b < 0 for b in batches)):
        raise ValueError("positive length and nonnegative batch sizes")
    return min(length, prod(1 + b for b in batches)) - 1


def ratio(n, width):
    # n cut vertices. A cyclic walk can omit the last, fictitious edge.
    return min((Q((q*n + width-2)//width, q), q) for q in range(1, width+1))


def minimax(length, batches):
    """Sharp success probability against any location, before private coins."""
    cuts = budget(length, batches)
    if cuts == length-1:
        return Q(1)
    if cuts < 2:
        return Q(0)
    return 1 / ratio(length-1, cuts-1)[0]


def schedule(length, batches):
    """Uniform ticket -> sorted cuts in 1..length-1. Use a balanced decision tree."""
    cuts = budget(length, batches)
    n = length-1
    if cuts == n:
        return np.arange(1, length)[None, :]
    if cuts < 2:
        return np.arange(1, cuts+1)[None, :]
    width = cuts-1
    _, q = ratio(n, width)
    start = np.arange(0, n*q-1, width)
    return np.sort((start[:, None] + np.arange(cuts)) % n + 1, axis=1)


def adversary(length, batches):
    """Exact least-favorable prior. The iterative superadditive extension is cubic in cuts."""
    cuts = budget(length, batches)
    n = length-1
    if cuts == n:
        return [Q(1, length)] * length
    if cuts < 2:
        return [Q(i == cuts) for i in range(length)]
    width = cuts-1
    if width == 1:
        return [Q(0), *([Q(1, n-1)] * (n-1)), Q(0)]
    g = [Q(0)] * width

    def at(i):
        return g[i % width] + i//width

    for j in [n, *range(2, width)]:
        price = min(-at(1-k*j)/k for k in range(1, width+1))
        if at(j) < price:
            g = [max(at(i-k*j)+k*price for k in range(width)) for i in range(width)]
    return [Q(0), *[(at(i+1)-at(i))/at(n) for i in range(1, n)], Q(0)]


def _integer_rows(weights):
    """Clear denominators exactly, including binary floats and large integers."""
    a = np.asarray(weights, object)
    if a.ndim != 2:
        raise ValueError("nonnegative finite rows")
    out = np.empty_like(a)
    for i, row in enumerate(a):
        try:
            p = [Q(x) for x in row]
        except (TypeError, OverflowError) as bad:
            raise ValueError("weight") from bad
        if any(x < 0 for x in p):
            raise ValueError("negative weight")
        d = lcm(*(x.denominator for x in p))
        out[i] = [int(x.numerator)*(d//int(x.denominator)) for x in p]
    return out


def best(weights, batches):
    """Optimal cuts for each row of nonnegative rational or finite float weights."""
    w = _integer_rows(weights)
    count, length = w.shape
    cuts = budget(length, batches)
    if cuts == length-1:
        return np.tile(np.arange(1, length), (count, 1))
    # The endpoints are free. An edge pays out only if both vertices are present.
    bottom = -1-w.sum(1)
    value = np.empty((count, cuts+1, 2), object)
    value[:] = bottom[:, None, None]
    value[:, 0, 1] = 0
    prev = np.empty((length, count, cuts+1, 2), bool)
    for i in range(1, length):
        left, right = value.transpose(2, 0, 1)
        plus = right[:, :-1] + w[:, i-1, None]
        prev[i, :, :, 0] = right >= left
        prev[i, :, 1:, 1] = plus >= left[:, :-1]
        nxt = np.empty_like(value)
        nxt[:, :, 0] = np.maximum(left, right)
        nxt[:, 0, 1] = bottom
        nxt[:, 1:, 1] = np.maximum(left[:, :-1], plus)
        value = nxt
    b = np.arange(count)
    keep = (value[:, -1, 1]+w[:, -1] >= value[:, -1, 0]).astype(int)
    k = np.full(count, cuts)
    out = np.empty((count, cuts), int)
    for i in range(length-1, 0, -1):
        take = keep != 0
        out[take, k[take]-1] = i
        follow = prev[i, b, k, keep]
        k -= keep
        keep = follow.astype(int)
    return out


def isolated(length, cuts):
    """Which error positions would receive an exact certificate?"""
    cuts = np.asarray(cuts)
    if cuts.ndim != 2 or cuts.dtype.kind not in "iu" or np.any((cuts < 1) | (cuts >= length)):
        raise ValueError("cut indices")
    marks = np.zeros((len(cuts), length+1), bool)
    marks[:, (0, length)] = True
    marks[np.arange(len(cuts))[:, None], cuts] = True
    return marks[:, :-1] & marks[:, 1:]


def ask(length, cuts, batches, reply):
    """Execute one partition. reply returns booleans 'E is strictly after cut'."""
    batches = tuple(batches)
    cap = budget(length, batches)
    if (len(cuts) > cap or any(not isinstance(i, (int, np.integer)) for i in cuts)
            or any(i >= j for i, j in zip([0, *cuts], [*cuts, length]))):
        raise ValueError("infeasible cuts")
    marks = [0, *cuts, length]
    start, end = 0, len(marks)-1
    for b in batches:
        width = end-start
        groups = min(width, b+1)
        if groups == 1:
            continue
        split = [start+i*width//groups for i in range(groups+1)]
        ans = list(reply([marks[i] for i in split[1:-1]]))
        if (len(ans) != groups-1 or any(type(x) not in (bool, np.bool_) for x in ans)
                or any(x < y for x, y in zip(ans, ans[1:]))):
            raise ValueError("inconsistent answers")
        j = sum(ans)
        start, end = split[j], split[j+1]
    return marks[start]+1, marks[end]
