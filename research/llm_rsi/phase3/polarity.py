"""Exact comparison of raw and source-flip-invariant evidence."""
from fractions import Fraction as F
from functools import lru_cache
from math import comb

MIXES = ((9, 12), (33, 59), (4, 78), (64, 5))
RELIABLE, MODERATE, SIGN = F(98, 100), F(54, 100), F(2, 5)


@lru_cache(None)
def coins(n, bias):
    p = (1+bias)/2
    # Integer weights and their common denominator.
    a, b = p.numerator, p.denominator
    return tuple(comb(n, i)*a**i*(b-a)**(n-i) for i in range(n+1)), b**n


@lru_cache(None)
def information(fast, middle, sign):
    """TV between conditional count laws for the two signs of a known axis."""
    a, x = coins(fast, RELIABLE)
    b, y = coins(middle, MODERATE)
    c, z = coins(fast+middle, sign)
    scores = [i*j*k for i in a for j in b for k in c]
    return F(sum(abs(p-q) for p, q in zip(scores, reversed(scores))), 2*x*y*z)


def ceiling(n, sign, mix):
    a, b = mix
    total = F()
    for i in range(n+1):
        for j in range(n-i+1):
            mass = comb(n, i)*comb(n-i, j)*a**i*b**j*(100-a-b)**(n-i-j)
            total += mass*information(i, j, sign)
    return total/100**n


def mixture(n, sign):
    return sum(ceiling(n, sign, p) for p in MIXES)/len(MIXES)


def two_sources(mix):
    """Bayes sign accuracy with one calibration and one unknown vote per source."""
    a, b = mix
    first = SIGN*(a*RELIABLE+b*MODERATE)/100
    second = (a*RELIABLE**2+b*MODERATE**2)/100
    return (1+second)/2, first*(1-second)/4


def table(n):
    rows = []
    for mix in MIXES:
        base, extra = two_sources(mix)
        rows.append(dict(mix=mix, pair=str(base), gain=str(extra),
                         invariant=str(ceiling(n, F(0), mix)), raw=str(ceiling(n, SIGN, mix))))
    return rows
