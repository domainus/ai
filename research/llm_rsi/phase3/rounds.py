"""Finite information budget and a constructive policy for hidden directions."""
from fractions import Fraction as Q
from itertools import combinations
from math import isqrt, prod

import numpy as np


def split(n, r):
    for cuts in combinations(range(1, n), r-1):
        yield tuple(j-i for i, j in zip((0, *cuts), (*cuts, n), strict=True))


def ceiling(d, info, bits=96):
    """Round the larger root of (dr-1)^2 = info*r*(1-r) upward."""
    z = info*(info+4*(d-1))
    scale = 1 << bits
    k = isqrt((scale**2*z.numerator)//z.denominator)
    upper = (2*d+info+Q(k+1, scale))/(2*(d*d+info))
    return min(Q(1), Q(-(-upper*scale//1), scale))


def bounds(d, alpha, groups):
    """Haar upper bound, and worst-direction lower bound for momentum."""
    if (type(d) is not int or d < 2 or alpha <= 0 or not groups
            or any(type(n) is not int or n <= 0 for n in groups)):
        raise ValueError("dimension, strength, groups")
    info, prev = Q(0), Q(1, d)
    for n in groups:
        info += n*d*Q(alpha)*(1+(d-2)*prev)
        prev = ceiling(d, info)
    a, b = Q(0), Q(1)
    for n in reversed(groups):
        beta = n*Q(alpha)
        h = 1+beta
        a, b = a+b*(1-1/h**2), b/h+(4*a+3*b)*beta/(d*h**2)
    low = 1/(d*b+3*a*d/(d+2))
    rough = (3*prod(1+n*Q(alpha) for n in groups)-1)/d
    return low, min(prev, rough)


def finite(d, alpha, n, r):
    designs = list(split(n, r))
    intervals = [bounds(d, alpha, v) for v in designs]
    lower, upper = zip(*intervals, strict=True)
    return max(lower), max(upper)


def gain_factor(d, q, n, sigma):
    """One identity suite, then unrestricted energy. For the general-rank check."""
    if not (0 < 2*q <= d and n >= 1 and sigma > 0):
        raise ValueError("requires weak rank at most half the dimension")
    return Q(15, 16)**2*d*q*(d-q)*(2+Q((n-1)*d, q))/Q(sigma)**2


def areas(p):
    """Sum of squared tangent norms, rotation Laplacian, coordinate probes."""
    d = len(p)
    total = np.zeros_like(p)
    count = 0.
    tangents = []
    for i, j in combinations(range(d), 2):
        h = np.zeros_like(p)
        h[i, j], h[j, i] = 1., -1.
        t = h@p-p@h
        tangents.append(t)
        count += (t*t).sum()
        total += h@t-t@h
    return count, total, np.array(tangents)
