"""Exact scale elimination, curvature, modal design and critical slope checks."""

from fractions import Fraction as Q
from itertools import combinations
import json
from math import prod

from ..censored.certificate import floor12, log_bounds
from .cycles import certificate as cycles


def add(*bounds):
    return tuple(map(sum, zip(*bounds, strict=True)))


def times(b, interval):
    x, y = interval
    return (b*x, b*y) if b >= 0 else (b*y, b*x)


def minus(x, y):
    return add(x, times(-1, y))


def term(x, y):
    """Enclose x log(x/y) including ratios strictly below one."""
    return times(x, log_bounds(x, y)) if x >= y else times(-x, log_bounds(y, x))


def fg(x):
    return term(x+2, x), times(-1, term(x, x+2))


def uniform(parts):
    if len(parts) == 1:
        return Q(0), Q(0)
    base = fg(sum(parts))[0]
    return times(Q(1, 8), add(*(times(x, minus(fg(x)[0], base)) for x in parts)))


def uniform_checks():
    info = []
    for d in range(1, 9):
        inside = uniform([1]*(d-1)+([8-d] if d < 8 else []))
        if d < 8:
            outside = uniform([1]*d)
            if d in (1, 7):
                assert inside == outside
            else:
                assert inside[0] > outside[1]
        info.append(inside)
    assert info[6] == info[7]
    assert all(a[1] < b[0] for a, b in zip(info[:6], info[1:7], strict=True))
    unit = times(Q(1, 7), info[6])
    for n in range(1, 9):
        loss = minus(times(n, unit), info[n-1])
        if n == 6:
            assert 0 < loss[0] < loss[1] < Q(1562, 10**6)
        elif n != 7:
            assert loss[0] > Q(196, 10000)
    # Check the standalone objective separately by unbounded integer knapsack.
    opt = [(Q(0), Q(0))]
    for width in range(1, 217):
        values = [add(opt[width-n], info[n-1]) for n in range(1, min(width, 8)+1)]
        opt.append(tuple(map(max, zip(*values, strict=True))))
    for n, sevens, sixes in ((192, 24, 4), (216, 30, 1)):
        assert n == 7*sevens+6*sixes
        assert opt[n] == add(times(sevens, info[6]), times(sixes, info[5]))
    return {"per_list": [floor12(x) for x in info], "per_slot": floor12(unit)}


def curvature():
    """Rational-function identities by interpolation after clearing denominators."""
    # -f''/4 for each of the four defining contributions.
    for p in map(Q, range(0, 13)):
        # Avoid poles by staying in the closed unit interval.
        p /= 12
        def cur(x, y):
            return (x-y)**2/(4*(p*x+(1-p)*y))
        a, b, c, d = cur(3, 1), cur(1, 3), cur(6, 8), cur(8, 6)
        assert a > d and b > c
        den = 2*(4-p)*(p+3)*(3-2*p)*(2*p+1)
        assert (2*b-a-2*c+d)*den == 5*(2*p*p+25*p-6)
        for l in range(1, 8):
            r = Q(l+2, l)
            loss = a+c-cur(3, r)-(l-1)*cur(1, r)
            full = (1+2*p)*(8-2*p)*(l+2+2*(l-1)*p)*(l+2-2*p)
            assert full*loss == ((1-p)*(l+2)*(l+26)+p*9*(l*l-2*l+4)
                                 -4*(l-1)*(l-7)*p*(1-p))
    # exp(g'(0)). Linear (y-x) terms in the derivatives sum to zero.
    terms = ((2, 1, 3), (-1, 3, 1), (-2, 6, 8), (1, 8, 6))
    assert sum(k*(y-x) for k, x, y in terms) == 0
    assert prod(Q(x, y)**(k*x) for k, x, y in terms) == Q(256, 243)**5 > 1
    return 13*8


def mask_checks():
    """All nonempty supports with favorite 0. Include universal failures."""
    count = 0
    labels = set(range(8))
    for d in range(1, 9):
        for support in combinations(labels, d):
            cells = [{j} for j in support]
            if d < 8:
                cells.append(labels.difference(support))
            off = labels.difference(next(c for c in cells if 0 in c))
            l = len(off)
            for j in labels:
                k = l+2*(j in off)
                r = Q(l+2, k)
                assert 1 <= r <= 3
                mass = [r*(1+2*(j == z))+(30-10*r)*(z == 0) for z in range(8)]
                assert min(mass) > 0 and sum(mass) == 30
                for cell in cells:
                    predicted = 30-l-2 if 0 in cell else Q((l+2)*(len(cell)+2*(j in cell)), k)
                    assert sum(mass[z] for z in cell) == predicted
                    count += 1
    return count


def values(c, rho=1):
    def d(x, y):
        if c is None:
            return add(term(x, y), (y-x, y-x))
        return add(term(x, y), term(c+10-x, c+10-y))
    a, b = min(rho, 3), min(7*rho, 9)
    return d(3, a), d(9, b), d(b, 9), d(a, 3)


def gamma(c, rho=1):
    a, b, e, d = values(c, rho)
    options = (b, e, times(Q(1, 2), add(a, b)), times(Q(1, 2), add(e, d)),
               times(Q(1, 2), a), times(Q(1, 2), d), times(Q(1, 3), add(a, d)))
    return tuple(map(max, zip(*options, strict=True)))


def directed():
    r = times(2, log_bounds(3, 1))
    k = times(Q(2, 3), log_bounds(12, 1))
    pair = times(Q(1, 2), k)
    f, g = fg(1)
    for x in (5, 6):
        t, u = fg(x)
        assert max(minus(f, u)[1], minus(t, g)[1]) < k[0]
    assert 2*r[1] < 3*k[0] and k[1] < r[0]
    a, b, e, d = values(4)
    ai, bi, _, di = values(None)
    assert ai[0] > max(b[1], d[1]) and di[0] > e[1]
    _, b8, _, d8 = values(8)
    assert ai[0]+3*b8[0] > 2*d[1] and ai[0]+3*bi[0] > 2*d8[1]
    assert gamma(4)[1] < 2*k[0]-r[1]
    assert gamma(20, 3) == (0, 0)
    lo, hi = Q("35.32313498"), Q("35.32313500")
    low, high = Q("1.01336173"), Q("1.01336174")
    assert gamma(lo)[0] > pair[1] and gamma(hi)[1] < pair[0]
    assert gamma(20, low)[0] > pair[1] and gamma(20, high)[1] < pair[0]
    num, den = minus(times(3, k), times(2, r)), minus(r, k)
    price = num[0]/den[1], num[1]/den[0]
    assert Q("1.06426693") < price[0] < price[1] < Q("1.06426694")
    return {key: floor12(x) for key, x in {
        "single_c20_known": gamma(20), "single_c4_known": gamma(4),
        "pair_per_slot": pair, "triple_per_slot": times(Q(1, 3), r),
        "pair_slope": times(192, pair), "triple_slope": times(64, r),
        "price_to_triple": price}.items()}


def certificate():
    return {"mask_cells": mask_checks(), "curvature_points": curvature(),
            "uniform_floor_1e12": uniform_checks(), "directed_floor_1e12": directed(),
            "singleton": cycles()}


if __name__ == "__main__":
    print(json.dumps(certificate(), indent=2, sort_keys=True))
