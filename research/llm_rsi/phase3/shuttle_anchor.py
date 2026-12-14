"""54I. A scoring rule applied to the procedure that revises it."""

from math import exp, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

H = .2
L = sqrt(1+H**2)
RADII = (1/L, sqrt((1+H/L)/2))
FACTORS = (2*L, 2*sqrt(2*H*L))
VERTICES = np.array([[0., 0.], [1., H], [1., -H]])
GOAL = np.array([1., 0.])


def density(t):
    return np.exp(-np.square(t)/2)/sqrt(2*pi)


def edges():
    for i in range(3):
        a, b, c = VERTICES[[(i+j) % 3 for j in range(3)]]
        length = np.linalg.norm(a-b)
        n = (a-b)/length
        ray = np.array([-n[1], n[0]])
        if ray @ (a-c) < 0:
            ray = -ray
        yield length, n, ray


def response(x, sigma):
    """Return D F_s, the smoothing cost and the stopped self update."""
    if sigma <= 0:
        raise ValueError("noise must be positive")
    j = np.zeros((2, 2))
    for length, n, ray in edges():
        w = length*density(x@n/sigma)*ndtr(x@ray/sigma)/sigma
        j += w*np.outer(n, n)
    return j, sigma**2*np.trace(j), j@x


def win(x, sigma, *, upper=True):
    """Probability of a win (or a loss). Integrate the smaller tail directly."""
    if sigma <= 0:
        raise ValueError("noise must be positive")
    sign = 1 if upper else -1

    def term(z):
        return density(z)*ndtr(sign*(x[0]+H*abs(x[1]+sigma*z))/sigma)

    edge = -x[1]/sigma
    return quad(term, -40., 40., points=[p for p in (edge, 0.) if abs(p) < 40],
                epsabs=1e-100, epsrel=5e-12, limit=160)[0]


def direction(t):
    return np.array([np.cos(t), np.sin(t)])


def cell(i, sigma):
    """Finite-noise diagnostic in a small neighborhood of a maximum-margin axis."""
    if i not in (0, 1) or not .04 <= sigma <= .25:
        raise ValueError("triangle cell or diagnostic scale")
    angle = pi if not i else (pi/2+np.arctan(H))/2

    def cost(t):
        return response(direction(t), sigma)[1]

    r = minimize_scalar(cost, method="bounded", bounds=(angle-.16, angle+.16),
                        options={"xatol": 1.e-12})
    if not r.success:
        raise ArithmeticError("cell minimization")
    x = direction(r.x)
    return dict(angle=float(r.x), shift=float((r.x-angle)/sigma**2),
                price=float(r.fun), margin=RADII[i],
                scaled=float(r.fun/(sigma*density(RADII[i]/sigma))),
                predicted=FACTORS[i], wins=win(x, sigma))


def crossing(sigma):
    a, b = cell(0, sigma), cell(1, sigma)
    rate = (b["price"]-a["price"])/(b["wins"]-a["wins"])
    return dict(sigma=sigma, cells=[a, b], anchor=rate,
                normalized=rate/(sigma*density(RADII[1]/sigma)))


def flow(d, b, anchor, sigma):
    """Two outcomes a unit distance apart. Anchor is the external coefficient."""
    return (1-d*d)*exp(-.5*(d/sigma)**2)*(d+anchor*b)/(sigma*sqrt(2*pi))


if __name__ == "__main__":
    for noise in (.25, .2, .15, .1, .08, .05):
        row = crossing(noise)
        print(noise, row["anchor"], row["normalized"], row["cells"][1]["shift"])
