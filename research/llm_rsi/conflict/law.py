"""Exact two-setting selection polynomials. No sampled evidence is used here."""

from fractions import Fraction as Q
import json
from math import comb

import sympy as sp

P = sp.Symbol("p")
ROUTES = ("alternate", "shared", "fresh", "critical", "mixed")
MIX = {"critical": Q(1, 2), "mixed": Q(2, 3)}


def polynomial(route, n=8):
    """F (a pass), T (correct first pass) and normalized drift g."""
    if type(n) is not int or n < 1 or route not in ROUTES:
        raise ValueError("unknown width or schedule")
    if route in MIX:
        w = MIX[route]
        return tuple(sp.expand((1-w)*a+w*b) for a, b in
                     zip(polynomial("alternate", n), polynomial("shared", n), strict=True))
    a, b = 3*(1-P)/8, (7+P)/8
    h, l = (a, Q(3, 8)), (b, Q(-1, 8))
    paths = {"alternate": ((h, l), (l, h)), "shared": ((h,), (l,)),
             "fresh": ((((a+b)/2, Q(1, 8)),),)}[route]
    fail = gain = 0
    for path in paths:
        prefix = 1
        for j in range(n):
            miss, advantage = path[j % len(path)]
            gain += prefix*advantage
            prefix *= miss
        fail += prefix
    accepted = sp.expand(1-fail/len(paths))
    g = sp.expand(gain/len(paths))
    return accepted, sp.expand(P*accepted+P*(1-P)*g), g


def bernstein(expr):
    """Coefficients in the nonnegative Bernstein basis on [0,1]."""
    poly = sp.Poly(expr, P)
    n = poly.degree()
    if n < 0:
        return [Q(0)]
    return [sum(Q(poly.nth(j))*Q(comb(i, j), comb(n, j)) for j in range(i+1))
            for i in range(n+1)]


def at(expr, p):
    return Q(expr.subs(P, p))


def outcomes(route, c=1, power=1, n=8):
    """Endpoint mechanisms with positive probability for strict decreasing g."""
    if type(c) not in (Q, int) or type(power) not in (Q, int) or c <= 0 or power < 1:
        raise ValueError("expected exact positive pressure and batch power at least one")
    f, _, g = polynomial(route, n)
    if min(bernstein(-g.diff(P))) <= 0:
        raise ValueError("strictly decreasing gain not certified")
    result = {}
    for e in (0, 1):
        d = c*at(f, e)
        a = (2*e-1)*c*at(g, e)
        result[str(e)] = dict(d=str(d), a=str(a), finite=d > power,
                              infinite=0 <= a < power)
    result["interior"] = at(g, 0) > 0 > at(g, 1)
    return result


def certificate():
    result = {}
    for route in ROUTES:
        f, t, g = polynomial(route)
        derivative = bernstein(-g.diff(P))
        if min(derivative) <= 0 or min(bernstein(t.diff(P))) <= 0 or min(bernstein((t-f).diff(P))) <= 0:
            raise ArithmeticError("monotonicity")
        result[route] = {"gain": [str(at(g, i)) for i in (0, 1)],
                         "negative_derivative": list(map(str, derivative)),
                         "limits": outcomes(route)}
    f, _, shared = polynomial("shared")
    alternate = polynomial("alternate")[2]
    if min(bernstein(-f.diff(P))) <= 0:
        raise ArithmeticError("Goodhart reversal")
    switches = []
    for e in (0, 1):
        w = at(alternate, e)/at(alternate-shared, e)
        g = w*shared+(1-w)*alternate
        if at(g, e) != 0:
            raise ArithmeticError("root identity")
        switches.append({"p": e, "rho": str(w), "log_constant_c1": str(-1/at(g.diff(P), e))})
    left = Q(50845420, 10**8)
    right = left+Q(1, 10**8)
    mixed = polynomial("mixed")[2]
    if not at(mixed, left) > 0 > at(mixed, right):
        raise ArithmeticError("mixture root")
    width = {}
    for n in range(1, 9):
        g = polynomial("shared", n)[2]
        width[str(n)] = [str(at(g, e)) for e in (0, 1)]
    adverse = {r: outcomes(r, Q(51, 50)) for r in ("alternate", "fresh")}
    if not adverse["alternate"]["0"]["finite"] or adverse["fresh"]["0"]["finite"]:
        raise ArithmeticError("long-run counterexample")
    return {"routes": result, "switches": switches, "shared_by_width": width,
            "mixed_root": [str(left), str(right)], "pressure_51_50": adverse}


if __name__ == "__main__":
    print(json.dumps(certificate(), sort_keys=True, indent=2))
