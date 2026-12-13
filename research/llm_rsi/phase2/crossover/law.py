"""Exact coin integration, effect arithmetic and the two registered uncertainty families."""

from fractions import Fraction as Q
from math import comb, lcm

import numpy as np

WIDTH = 8
L = 3**WIDTH*lcm(*range(1, WIDTH+1))
UNIT = 2*L
BOUNDS = {"D": 1, "T": 1, "P": 1, "D-T": 1, "T-P": 1, "2T-D": 2, "2P-D": 2}
TESTS = {"D": Q(1, 200), "2T-D": Q(0), "2P-D": Q(0)}


def coefficients(a, b):
    """Scaled probability that one specified unanimous or two-vote draw wins."""
    if min(a, b) < 0 or a+b > WIDTH:
        raise ValueError("slate counts")
    sure, coin = Q(), Q()
    for j in range(b+1):
        if a+j == 0:
            continue
        weight = Q(2**(b-j)*L, 3**b*(a+j))
        if a:
            sure += weight*comb(b, j)
        if j:
            coin += weight*comb(b-1, j-1)
    if sure.denominator != 1 or coin.denominator != 1 or int(sure) % 3:
        raise ArithmeticError("inadmissible winner scale")
    return int(sure), int(coin)


WEIGHTS = np.zeros((WIDTH+1, WIDTH+1, 2), np.int64)
for _a in range(WIDTH+1):
    for _b in range(WIDTH+1-_a):
        WEIGHTS[_a, _b] = coefficients(_a, _b)


def check(votes, wrong):
    if (votes.shape != wrong.shape or votes.ndim != 2 or votes.shape[1] != WIDTH or
            votes.dtype.kind not in "iu" or wrong.dtype != bool or
            (votes < 0).any() or (votes > 3).any()):
        raise ValueError("vote or truth layout")


def wins(votes, wrong):
    """Each row is an eight-draw group. Return wrong and correct admission mass."""
    check(votes, wrong)
    hi, lo = votes == 3, votes == 2
    a, b = hi.sum(1), lo.sum(1)
    sure, coin = WEIGHTS[a, b].T
    bad = sure*(hi & wrong).sum(1) + coin*(lo & wrong).sum(1)
    return bad, sure*a + coin*b - bad


def matched(left, right, wrong):
    """Wrong **same index** under a common order and common per-index coins."""
    check(left, wrong)
    check(right, wrong)
    high, low = np.maximum(left, right), np.minimum(left, right)
    full, partial = high == 3, high == 2
    sure, coin = WEIGHTS[full.sum(1), partial.sum(1)].T
    return (sure*(wrong & (low == 3)).sum(1)
            + (sure//3)*(wrong & full & (low == 2)).sum(1)
            + coin*(wrong & partial & (low == 2)).sum(1))


def effects(w):
    """Numerators per group on scale 2L. Panel is the second character."""
    base = w["0A"] + w["0B"]
    d = w["AA"] + w["BB"] - base
    t = w["AB"] + w["BA"] - base
    p = w["PA"] + w["PB"] - base
    return {"D": d, "T": t, "P": p, "D-T": d-t, "T-P": t-p,
            "2T-D": 2*t-d, "2P-D": 2*p-d}


def moments(values, bound):
    """Python integers before aggregation. Pooled sums of squares can exceed int64."""
    if values.ndim != 1 or values.dtype.kind != "i" or not len(values):
        raise ValueError("signed integer groups required")
    if int(values.min()) < -bound*UNIT or int(values.max()) > bound*UNIT:
        raise ValueError("effect outside registered range")
    v = list(map(int, values))
    return len(v), sum(v), sum(x*x for x in v)


def interval(rows, bound):
    n, total, ss = map(sum, zip(*rows, strict=True))
    mean, second = Q(total, n*UNIT), Q(ss, n*UNIT**2)
    # lambda = 1/k. Minimize only over the registered grid.
    half, k = min((second/(2*bound*(k-1)) + Q(8*bound*k, n), k)
                  for k in (2, 4, 8, 16, 32, 64, 128))
    return dict(mean=mean, second=second, k=k, lower=mean-half, upper=mean+half)


def sign(wins):
    if type(wins) is not int or not 0 <= wins <= 8:
        raise ValueError("eight independent pairs")
    return Q(sum(comb(8, j) for j in range(wins, 9)), 256)


def assess(rows):
    """Rows in fixed seed order. Holm ties use insertion order of TESTS."""
    if len(rows) != 16 or any(set(r) != set(BOUNDS) or any(m[0] != 7680 for m in r.values())
                              for r in rows):
        raise ValueError("incomplete crossover")
    estimates = {x: interval([r[x] for r in rows], b) for x, b in BOUNDS.items()}
    decisions = {}
    for x, cut in TESTS.items():
        blocks = [Q(rows[i][x][1] + rows[i+1][x][1], 2*7680*UNIT) - cut
                  for i in range(0, 16, 2)]
        wins = sum(v > 0 for v in blocks)
        decisions[x] = dict(margin=estimates[x]["mean"]-cut, blocks=blocks,
                            wins=wins, raw=sign(wins), lower=estimates[x]["lower"]-cut,
                            upper=estimates[x]["upper"]-cut)
    adj = Q()
    for j, test in enumerate(sorted(decisions.values(), key=lambda t: t["raw"])):
        adj = min(Q(1), max(adj, (len(TESTS)-j)*test["raw"]))
        test["holm"] = adj
        passed = adj <= Q(1, 20) and test["lower"] > 0
        test["decision"] = "supported" if passed else ("missed" if test["margin"] <= 0 else "unresolved")
        test["against"] = test["upper"] <= 0
    return estimates, decisions
