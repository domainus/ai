"""Exact credit laws given only the size and signs of a residue group."""

from fractions import Fraction as Q


RULES = ("down", "symmetric", "up")
SIZES = (15, 16)


def skew(rule, r, variance):
    """Draw Y with mean zero, a given second moment and support in [-r, r]."""
    d = Q(variance)
    if rule not in RULES or type(r) is not int or r < 0 or not 0 <= d <= r*r:
        raise ValueError("invalid direction, radius or variance")
    if not d:
        return {0: Q(1)}
    if rule == "symmetric":
        edge = d/(2*r*r)
        masses = {-r: edge, 0: 1-2*edge, r: edge}
    else:
        u = d//r
        sign = 1 if rule == "down" else -1
        masses = {-r*sign: (d+u*(u+1))/((r+u)*(r+u+1)),
                  u*sign: (r*(u+1)-d)/(r+u), (u+1)*sign: (d-r*u)/(r+u+1)}
    return dict(sorted((k, v) for k, v in masses.items() if v))


def credit(rule, yes, no):
    if any(type(k) is not int or k < 0 for k in (yes, no)):
        raise ValueError("invalid grade counts")
    s = yes-no
    d = max(Q(0), Q((yes+no)**2, 8)-s*s)/4
    return {s+2*y: p for y, p in skew(rule, min(yes, no), d).items()}


def distribution(rule, b):
    """Balanced rounding within each of two panels of 8 and b-8 copies."""
    if b not in SIZES:
        raise ValueError("unknown panel")
    out = {}
    for yes in (b//2, (b+1)//2):
        for x, p in credit(rule, yes, b-yes).items():
            out[x] = out.get(x, 0)+p/2
    return dict(sorted(out.items()))
