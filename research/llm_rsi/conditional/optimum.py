"""Exact tradeoff between worst-case protection and variance of total credit."""

from fractions import Fraction as Q


def adjacent(x):
    low = x//1
    p = x-low
    yield low, 1-p
    if p:
        yield low+1, p


def phi(x, h):
    if type(h) is not int or h < 2:
        raise ValueError("cap must be at least two")

    def square(y):
        return sum(k*k*p for k, p in adjacent(y))
    return (square(Q(x))+(h-1)*square(Q(x)/(h-1)))/h


def inverse(v, h):
    """Invert the piecewise linear cost, including integer rounding."""
    v = Q(v)
    if v < 0:
        raise ValueError("negative variance")
    low, high = 0, 1
    while phi(high, h) < v:
        low, high = high, 2*high
    while high-low > 1:
        mid = (low+high)//2
        if phi(mid, h) < v:
            low = mid
        else:
            high = mid
    return low+Q(h, 2*(1+low+low//(h-1)))*(v-phi(low, h))


def check(b, h, v):
    if type(b) is not int or type(h) is not int or min(b, h) < 1 or v < 0:
        raise ValueError("invalid batch, cap or budget")


def frontier(b, h, v):
    """Return the maximal second moment by absolute net count."""
    check(b, h, v)
    if h == 1:
        return {s: Q(s*s) for s in range(b%2, b+1, 2)}
    x = inverse(Q(v), h)
    return {b-2*k: min(Q(h*(k*k+(b-k)**2)), b*b+Q(v)-4*k*max(0, b-x-h*k))
            for k in range(b//2+1)}


def totals(b, h, v, k):
    """A distribution of attainable minority and majority weight totals."""
    check(b, h, v)
    v = Q(v)
    if type(k) is not int or not 0 <= k <= b//2:
        raise ValueError("invalid minority count")
    ell = b-k
    if h == 1:
        return {(k, ell): Q(1)}
    vf = h*(k*k+ell*ell)-b*b
    split = 0 < h*k < b
    x = min(inverse(Q(v), h), Q(b-h*k)) if split else 0
    first = phi(x, h)
    mix = min(Q(1), Q(v-first, vf-first)) if vf > first else Q(0)
    law = {}

    def add(a, total, probability):
        key = a, total-a
        if probability:
            law[key] = law.get(key, 0)+probability

    if split:
        for a, mean, prob in [(h*k, b-x, Q(1, h)), (0, b+x/(h-1), Q(h-1, h))]:
            for t, u in adjacent(mean):
                add(a, t, (1-mix)*prob*u)
    else:
        add(b, b, (1-mix)*Q(k, b))
        add(0, b, (1-mix)*Q(ell, b))
    add(h*k, h*k, mix/h)
    add(0, h*ell, mix/h)
    add(0, 0, mix*Q(h-2, h))
    return law


def upper(values, x):
    """Largest expectation with mean x over a one-dimensional finite support."""
    candidates = [values[x]] if x in values else []
    for a in values:
        for b in values:
            if a < x < b:
                candidates.append(((b-x)*values[a]+(x-a)*values[b])/(b-a))
    return max(candidates)


def reliable(b, h, v, R, mu=Q(3, 4)):
    """Minimax slope and extra variance for a reliable type."""
    g = frontier(b, h, v)
    e = b%2
    R, x = Q(R), b*Q(mu)
    if not e <= R <= min(g.values()) or not e <= x <= b:
        raise ValueError("infeasible protection or reliability")
    t = -min((R-e)/b, min((g[s]-R)/s for s in g if s))
    return t, upper({s: max(Q(0), R+t*s-s*s) for s in g}, x)
