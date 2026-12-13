"""Exact paired-grading laws on finite, unsealed proof populations."""
from fractions import Fraction as F
from functools import lru_cache

import numpy as np


def scale(old, new, rule):
    # Can a new client witness a gain or a loss? Integers in doubled units.
    pos = int(bool(new & ~old))
    neg = int(bool(old & ~new))
    if rule == "uniform":
        return 0, 2
    if rule == "active":
        return 0, 2*max(pos, neg)
    if rule == "range":
        return pos-neg, pos+neg
    raise ValueError("unknown design")


def law(old, new, difference, rule):
    """Aggregate the sampling distribution of a single normalized grade."""
    rows = len(old)
    outcomes = np.asarray(difference)
    if (not rows or outcomes.ndim != 2 or len(outcomes) != rows or not outcomes.shape[1]
            or outcomes.dtype.kind != "i" or not np.isin(outcomes, (-1, 0, 1)).all()):
        raise ValueError("need a signed difference table")
    c, w = 0, 0
    mass = [0, 0, 0]
    for i, j, values in zip(old, new, outcomes, strict=True):
        offset, width = scale(int(i), int(j), rule)
        c += offset
        w += width
        for x in values:
            v = 2*int(x)-offset
            if not width:
                if v:
                    raise ValueError("missed informative row")
            else:
                if v not in (-width, 0, width):
                    raise ValueError("invalid interval")
                mass[1+v//width] += width
    if sum(mass) != w*outcomes.shape[1]:
        raise ArithmeticError("sampling mass")
    return c, w, tuple(mass)


@lru_cache(None)
def sums(mass, n):
    """Integer coefficients, from n losses to n wins."""
    if n < 1 or min(mass) < 0 or sum(mass) < 1:
        raise ValueError("grade distribution")
    row = [1]
    for i in range(n):
        other = [0]*(len(row)+2)
        for j, v in enumerate(row):
            for k, multiplier in enumerate(mass):
                other[j+k] += v*multiplier
        row = other
    if sum(row) != sum(mass)**n:
        raise ArithmeticError("incomplete distribution")
    return tuple(row)


def performance(stats, rows, target, n):
    c, w, mass = stats
    if not w:
        if target:
            raise ValueError("bias")
        return F(0), F(0)
    total = sum(mass)
    mean = F(mass[2]-mass[0], total)
    if (c+w*mean)/(2*rows) != target:
        raise ValueError("bias")
    variance = (F(mass[0]+mass[2], total)-mean**2)*F(w, 2*rows)**2/n
    distribution = sums(mass, n)
    win = F(sum(v for z, v in enumerate(distribution, -n) if n*c+w*z > 0), total**n)
    return variance, win


def evaluate(old, new, d, budgets):
    target = F(int(d.sum()), d.size)
    table = {}
    for rule in ("uniform", "active", "range"):
        stats = law(old, new, d, rule)
        values = []
        for n in budgets:
            var, win = performance(stats, len(old), target, n)
            regret = max(F(0), target)-target*win
            values.append([float(v) for v in (var, win, regret)])
        table[rule] = dict(stats=stats, values=values)
    return dict(target=str(target), table=table)
