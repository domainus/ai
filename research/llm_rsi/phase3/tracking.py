"""Exact scalar sampling laws for the public moving-axis experiment."""

from math import erfc, exp, gamma, pi, sqrt

import numpy as np

HALF = sqrt(.5)
A0 = sqrt(32)


def spherical(d, size, rng):
    z = rng.standard_normal(size)
    return z / np.sqrt(z*z + rng.chisquare(d-1, size))


def rotate(u, a, b, d, z, t, c, turn, rho=HALF):
    """Resolve the Gaussian in the current axis, transverse and other directions."""
    n = (1+b*a)*u + b*z/sqrt(d)
    transverse = np.sqrt(np.maximum(0., 1-u*u)) + b*t/sqrt(d)
    perp = transverse**2 + b*b*c/d
    return (rho*n + np.sqrt((1-rho*rho)*perp)*turn) / np.sqrt(n*n+perp)


def run(u, a, b, d, steps, rng):
    for _ in range(steps):
        z, t = rng.standard_normal((2, len(u)))
        u = rotate(u, a, b, d, z, t, rng.chisquare(d-2, len(u)),
                   spherical(d-1, len(u), rng))
    return u


def stationary(A):
    if not 0 < A <= 1:
        raise ValueError("below or at equality only")
    nu = 1-.5/(1+A)
    if A == 1:
        return 2*sqrt(nu/1.5)*gamma(.75)/gamma(.25)
    return nu/(1-.5*(1+A))


def optimal(A):
    if A <= 1:
        raise ValueError("supercritical only")
    return (1.5-sqrt(.25+2/A))/2


def onset(A, tau):
    """E[R] for the onset limit with b=a. Integrate against a squared normal."""
    if A <= 1 or tau <= 0:
        raise ValueError("invalid onset")
    growth = .5*(1+A)
    g = (1+A)-1/(1+A)
    scale = (growth-1)/g
    v = 1+(1-.5/(1+A))/(growth-1)
    x = sqrt(scale/(2*tau*v))
    return scale*(1-sqrt(pi)*x*exp(x*x)*erfc(x))


def crossing(d, n, reads):
    """One-link extrapolation for signed correlation at least 1/2."""
    r = .4769362762044699 / (4*sqrt(reads))  # erf inverse of .5
    tau = 16.5**n / d
    v = 1+(1-1/66)/15.5
    return erfc(sqrt(r/(2*tau*v*(1-r*(1088/33)/15.5))))


def sign_step(r, d, reads, rng):
    # Error of a normalized sign at signal 8 sqrt(reads/2) R.
    p = np.fromiter((.5*erfc(4*sqrt(reads)*x) for x in r), float, len(r))
    return 1-2*rng.binomial(d, p)/d


def links(d, n, reads, size, rng, count=6):
    """Carry the estimated signs. Conditional on their overlap all else resets."""
    corr = np.ones(size)
    for _ in range(count):
        start = spherical(d, size, rng)
        u = run(start, A0*corr, A0, d, n, rng)
        corr = sign_step(u*u, d, reads, rng)
        yield u*u, corr


def pilot(w, d, q, normal, residual):
    """Estimate W from q readings with one longitudinal and 2d-1 other noises."""
    centered = normal**2 + residual - 2*d
    squared = w*w + sqrt(d/q)*w*normal/4 + (d/(64*q))*centered
    return np.sqrt(np.maximum(0., squared))


def strength(w, estimates, d, count):
    # A zero vector means that no signal can be used. Treat it as S=0.
    denom = np.linalg.norm(estimates, axis=-1)
    out = np.zeros_like(denom)
    dot = (w*estimates).sum(-1)
    return 8*sqrt(count/2)/d * np.divide(dot, denom, where=denom > 0, out=out)
