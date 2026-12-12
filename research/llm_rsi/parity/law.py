"""Exact credit laws for a fixed graded list. No prompts or grader state."""

from fractions import Fraction as Q
from math import comb


RULES = ("signed", "slate", "shared", "shuffle", "drop", "quota")
SIZES = (15, 16)
H = 8


def parameters(b, h):
    if type(b) is not int or type(h) is not int or b < 1 or h < 1:
        raise ValueError("positive integer size and cap required")
    return divmod(b, h)


def optimal(b, h, fixed_total=False):
    """Maximal minimum second moment. A deterministic total can cost extra."""
    _, u = parameters(b, h)
    penalty = u*(h-u)
    r = b*h-Q(b*b-b*h+penalty, b-1+b%2)
    return r-penalty if fixed_total else r


def moment(rule, b, h=H, groups=None):
    """Minimum over fixed signs. Slates default to groups of eight then a remainder."""
    parameters(b, h)
    if groups is None:
        groups = (8,)*(b//8) + ((b%8,) if b%8 else ())
    if any(type(g) is not int or g < 1 for g in groups) or sum(groups) != b:
        raise ValueError("invalid partition")
    e = b%2
    if rule == "quota":
        return optimal(b, h)
    if rule == "signed":
        return Q(e)
    if rule == "shared":
        return Q(h*e)
    if rule == "drop":
        return Q(e+(h-1)*b)
    if rule == "slate":
        return Q(e+(h-1)*sum(g%2 for g in groups))
    if rule == "shuffle":
        rho = Q(sum(g*(g-1) for g in groups), b*(b-1)) if b > 1 else Q(0)
        return e+(h-1)*((1-rho)*b+rho*e)
    raise ValueError("unknown rule")


def coins(n, p):
    for k in range(n+1):
        yield k, comb(n, k)*p**k*(1-p)**(n-k)


def uniform(yes, no, k):
    for j in range(max(0, k-no), min(k, yes)+1):
        yield 2*j-k, Q(comb(yes, j)*comb(no, k-j), comb(yes+no, k))


def distribution(rule, b, h=H):
    """Conditional signed score on rounded balanced grades in 8+(7 or 8) positions."""
    if b not in SIZES or rule not in RULES:
        raise ValueError("unknown diagnostic")
    k, r = parameters(b, h)
    p = Q(1, h)
    out = {}

    def add(value, mass):
        if mass:
            out[value] = out.get(value, 0)+mass

    for final, mass in coins(b%2, Q(1, 2)):
        diff = 2*final-b%2
        yes, no = (b+diff)//2, (b-diff)//2
        if rule == "signed":
            add(diff, mass)
        elif rule in ("slate", "shared"):
            # Only the second group can be unbalanced.
            for active, u in coins(1, p):
                add(h*active*diff, mass*u)
        elif rule == "drop":
            for good, u in coins(yes, p):
                for bad, v in coins(no, p):
                    add(h*(good-bad), mass*u*v)
        else:
            if rule == "quota":
                sizes = [(k+1, Q(r, h)), (k, 1-Q(r, h))]
            else:
                sizes = [(8*i+(b-8)*j, u*v) for i, u in coins(1, p) for j, v in coins(1, p)]
            for n, u in sizes:
                for delta, v in uniform(yes, no, n):
                    add(h*delta, mass*u*v)
    if sum(out.values()) != 1 or sum(x*y for x, y in out.items()) != 0:
        raise ArithmeticError("conditional moments")
    if sum(x*x*y for x, y in out.items()) != moment(rule, b, h):
        raise ArithmeticError("panel does not attain the minimum")
    return dict(sorted(out.items()))
