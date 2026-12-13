"""Self-application with finite-energy tests of a linear feedback channel."""
from fractions import Fraction as Q

import numpy as np


def norm2(x):
    return (x*x).sum(axis=(-2, -1)) / x.shape[-1]


def shape(b, power=.5):
    """Full-rank test matrix, with total squared test length d."""
    _, s, v = np.linalg.svd(b)
    if np.any(s <= 0):
        raise ValueError("learner must be invertible")
    gain = s**power
    gain /= np.sqrt(np.mean(gain**2, axis=-1, keepdims=True))
    return (v.swapaxes(-1, -2)*gain[..., None, :])@v


def advance(b, f, t, y):
    """Only testers t and readings y are observed. f includes damping."""
    estimate = np.linalg.solve(t, y)
    return b+(np.eye(b.shape[-1])-b@estimate)@f


def moments(a, b, f, t, sigma):
    """Conditional mean and variance of squared residual on a unit signal."""
    d = a.shape[0]
    identity = np.eye(d)
    center = (identity-b@a)@(identity-f@a)
    l, r = np.linalg.solve(t.T, b.T).T, f@a
    mean = norm2(center)+sigma**2*norm2(l)*norm2(r)
    linear = np.sum((l.T@center@r.T)**2)
    square = np.sum((l.T@l)**2)*np.sum((r@r.T)**2)
    return mean, 4*sigma**2/d**3*linear+2*sigma**4/d**4*square


def oracle_multiplier(a, b, t, sigma):
    """Best one-step right multiplier in expectation if a were known."""
    e = np.eye(len(a))-b@a
    w = sigma**2*norm2(np.linalg.solve(t.T, b.T).T)
    z = np.linalg.solve(e.T@e+w*np.eye(len(e)), e.T@e)
    return np.linalg.solve(a.T, z.T).T


def pair(g, first=False):
    # One quarter of coordinates have gain 1/16. Exact starting states.
    e = Q(15, 16)**(2**g)
    b = 16*(1-e)
    c = 1-Q(15, 16)**2 if first else b/16
    risk, spread = e*e/4, (3+b)**2/16
    return dict(zero=risk, bias=risk*(1-c)**2, penalty=spread*(3+c*c)/4,
                slope=risk*c, quadratic=risk*c*c,
                ratio=spread*4/(3+b*b))


def crossover(g):
    if type(g) is not int or not 2 <= g <= 6:
        raise ValueError("two distinct teacher multipliers required")
    live, first = pair(g), pair(g, True)
    return (first["bias"]-live["bias"])/(live["penalty"]-first["penalty"])
