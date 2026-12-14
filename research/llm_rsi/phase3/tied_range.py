"""Finite-signal information retained by 38D's invariant swap verifier."""
from math import atanh, comb, log

import numpy as np
from scipy.special import digamma, logsumexp


def log_volume(m, d, r):
    """Expected log determinant of r fixed coordinates of a uniform projector."""
    return sum(digamma((d-i)/2)-digamma((m-i)/2) for i in range(r))


def patterns(m, d, r):
    """Return exponent, log geometric weight and log arithmetic weight."""
    if not (0 < d <= m and 0 < 2*r <= m):
        raise ValueError("swap dimensions")
    for i in range(r+1):
        for j in range(r+1):
            u = i+j
            v = 2*r-u
            if u <= d and v <= m-d:
                add = log(comb(r,i)*comb(r,j))
                low = log_volume(m,d,u) + log_volume(m-u,m-d,v)
                high = log(comb(m-2*r,d-u))-log(comb(m,d))
                # When the smaller subspace fits in one marked block, its
                # extreme terms sum to a single projected volume.
                h = min(d, m-d)
                geometric = log_volume(m,r,h) if abs(i-j) == h else low+add
                yield i-j, geometric, high+add


def bounds(m, d, r, rho):
    """Analytic bounds evaluated in float64, in units of known-shape KL."""
    if not 0 < rho < 1:
        raise ValueError("positive finite signal")
    exponents, low, high = np.array(list(patterns(m,d,r))).T
    shift = 2*atanh(rho)*exponents
    factor = m*(1-rho**2)/(4*r*d*rho**2)
    return max(0., factor*logsumexp(low+shift)), min(1., factor*logsumexp(high+shift))


def intercept(m, d, r):
    """Exact linear growth rate and limiting offset of E log det in 2 atanh rho."""
    return max((i, float(g)) for i,g,_ in patterns(m,d,r))


if __name__ == "__main__":
    for rows in [160, 192, 256, 512]:
        print(rows, *(np.round(bounds(rows,128,2,rho),7) for rho in (.5,.96,.9999)))
