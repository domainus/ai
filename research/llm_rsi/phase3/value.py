"""Value of one scalar experiment for a later choice under a linear Gaussian model."""

from math import erfc, exp, fsum, pi, sqrt

import numpy as np


def upside(distance):
    """E[(Z - |distance|)+] for a standard Gaussian Z."""
    x = abs(distance)
    if x > 38:  # Beyond the useful floating-point tail.
        return 0.
    return max(0., exp(-.5*x*x)/sqrt(2*pi)-.5*x*erfc(x/sqrt(2)))


def envelope(intercepts, slopes):
    """E[max_j(a_j + b_j Z)] - max_j a_j via increasing envelope slopes."""
    lines = sorted(zip(slopes, intercepts, strict=True))
    if not lines:
        raise ValueError("empty menu")
    hull = []
    for b, a in lines:
        if hull and b == hull[-1][0]:
            hull.pop()  # Same slope, sorted intercepts.
        while hull:
            prev, level, left = hull[-1]
            cross = (level-a)/(b-prev)
            if cross > left:
                break
            hull.pop()
        hull.append((b, a, cross if hull else -float("inf")))
    return fsum((b-prev)*upside(x) for (prev, _, _), (b, _, x) in zip(hull, hull[1:]))


def forecast(mean, cov, probes, menus):
    """Predict the mean gain over future menus for each possible unit-noise probe."""
    if not menus:
        raise ValueError("no future menus")
    changes = cov @ probes.T
    changes /= np.sqrt(1+(probes.T*changes).sum(0))
    scores = np.zeros(len(probes))
    for menu in menus:
        now, sensitivity = menu @ mean, menu @ changes
        scores += np.array([envelope(now.tolist(), col.tolist()) for col in sensitivity.T])
    return scores/len(menus)
