"""Pooled binary probes. Positions in these routines are zero-based."""

from fractions import Fraction as Q

import numpy as np


def price(length):
    """Worst-case expected tests per certificate, including optional abandonment."""
    if type(length) is not int or length < 1:
        raise ValueError("length")
    if length == 1:
        return Q(0)
    h = (length-1).bit_length()
    return h-1 + Q(length-(1 << (h-1)), length//2)


def prior(length):
    """One hard distribution, specified up to normalization."""
    price(length)
    return [i % 2 if length > 1 else 1 for i in range(length)]


def paired(length, ticket):
    """Uniform ticket in 0..floor(length/2)-1 rotates the pairs to split."""
    price(length)
    if length == 1:
        return [0]
    h = (length-1).bit_length()
    count = length//2
    k = length-(1 << (h-1))
    return [h-int(i//2 >= count or (i//2-ticket) % count >= k) for i in range(length)]


def tree(depths):
    """For each internal interval [a,b), return a cut k with answer E < k."""
    cuts = {}
    stack = []
    for j, d in enumerate(depths):
        stack.append((j, d))
        while len(stack) >= 2 and stack[-2][1] == stack[-1][1]:
            i, h = stack.pop()
            a, _ = stack.pop()
            cuts[a, j+1] = i
            stack.append((a, h-1))
    if stack != [(0, 0)]:
        raise ValueError("invalid alphabetic leaf depths")
    return cuts


def charge(weights, fee):
    """Minimum total weighted questions + fee per unresolved case. Exact for rational inputs."""
    p = [Q(0)]
    for x in weights:
        if x < 0:
            raise ValueError("negative weight")
        p.append(p[-1]+Q(x))
    n = len(p)-1
    if not n or fee < 0:
        raise ValueError("empty problem or negative fee")
    c = {(i, i+1): Q(0) for i in range(n)}
    for width in range(2, n+1):
        for i in range(n+1-width):
            j = i+width
            mass = p[j]-p[i]
            test = mass + min(c[i, k]+c[k, j] for k in range(i+1, j))
            c[i, j] = min(mass*fee, test)
    return c[0, n]


def optimal(prob):
    """Complete ordered-code DP in float64. Near ties can round either way."""
    p = np.asarray(prob, float)
    if p.ndim != 2 or p.shape[1] < 1 or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("expected nonnegative row probabilities")
    b, n = p.shape
    if not np.allclose(p.sum(1), 1):
        raise ValueError("row mass")
    c = np.zeros((b, n+1, n+1))
    k = np.zeros_like(c, int)
    # Never subtract nearly equal prefixes. A very rare suffix needs its own code.
    mass = p
    for w in range(2, n+1):
        mass = mass[:, :-1]+p[:, w-1:]
        i = np.arange(n+1-w)
        j = i+w
        h = i[:, None]+np.arange(1, w)
        v = c[:, i[:, None], h]+c[:, h, j[:, None]]
        c[:, i, j] = mass+v.min(2)
        k[:, i, j] = i+1+v.argmin(2)
    return c[:, 0, n], k
