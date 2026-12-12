"""Fixed-count first-pass probabilities, paired gains, and the saddle-node certificate."""

from fractions import Fraction as Q
from functools import cache
import json

import sympy as sp

from ..conflict.law import P, at, bernstein

ROUTES = ("prefix", "block", "shuffle", "fold", "priority")
X, Y = 3*(1-P)/8, (3+P)/4  # H and L rejection probabilities


def word(minority_high, index):
    """Ordered pass intensities for a single word, with zero-based minority index."""
    left = sp.S.One
    gain = sp.S.Zero
    for j in range(8):
        high = (j == index) == minority_high
        gain += left*(Q(3, 8) if high else Q(-1, 4))
        left *= X if high else Y
    return sp.expand(1-left), sp.expand(gain)


@cache
def polynomial(route):
    if route not in ROUTES:
        raise ValueError("unknown order")
    if route == "fold":
        a, b = polynomial("prefix"), polynomial("block")
        return tuple(sp.expand((17*x+8*y)/25) for x, y in zip(a, b, strict=True))
    f = g = sp.S.Zero
    for minority in (True, False):
        indices = {"prefix": (0, 1), "block": (7,), "shuffle": tuple(range(8)),
                   "priority": (0 if minority else 7,)}[route]
        for index in indices:
            accepted, drift = word(minority, index)
            f += accepted/(2*len(indices))
            g += drift/(2*len(indices))
    return f, sp.expand(P*f+P*(1-P)*g), g


def paired():
    """Gain and loss divided by p(1-p) under the physical replay pairing."""
    def factor(z):
        return sp.expand(sum(z**k for i in (0, 1) for k in range(i, 7))/16)
    return factor(Y), factor(X)


def positive(expr):
    """Strict sign throughout the unit interval by Bernstein coefficients."""
    if min(bernstein(expr)) <= 0:
        raise ArithmeticError("strict positivity not certified")


def bracket(expr, lo, hi):
    if not at(expr, lo)*at(expr, hi) < 0 or sp.Poly(expr, P).count_roots(lo, hi) != 1:
        raise ArithmeticError("root not isolated")
    return lo, hi


def bound(expr, low, high):
    """Interval enclosure on 0≤low≤high≤1 by signed monomials."""
    if not 0 <= low <= high <= 1:
        raise ValueError("expected a subinterval of [0,1]")
    a = b = Q()
    for (k,), c in sp.Poly(expr, P).terms():
        x, y = Q(c)*low**k, Q(c)*high**k
        a, b = a+min(x, y), b+max(x, y)
    return a, b


def rounded(lo, hi, places=10):
    scale = 10**places
    return [str(Q(lo*scale//1, scale)), str(Q(-(-hi*scale//1), scale))]


def fold(a, b):
    # rho(p) = a/(a-b). Its derivative has this numerator.
    d = sp.expand(a*b.diff(P)-b*a.diff(P))
    if (sp.Poly(d, P).count_roots(0, 1) != 1 or at(d, 0) >= 0 or at(d, 1) <= 0):
        raise ArithmeticError("wrong number or type of turning points")
    lo, hi = bracket(d, Q("0.72534214436558"), Q("0.72534214436559"))
    if bound(d.diff(P), lo, hi)[0] <= 0:
        raise ArithmeticError("multiple fold")
    al, ah = bound(a, lo, hi)
    dl, dh = bound(a-b, lo, hi)
    low, high = al/dh, ah/dl
    if not Q(".31954696") < low <= high < Q(".31954698"):
        raise ArithmeticError("fold prediction")
    # g'' = (1-rho)*a'' + rho*b''. Both terms are evaluated over the p bracket.
    terms = []
    for expr, l, r in ((a, 1-high, 1-low), (b, low, high)):
        terms.append([x*z for x in (l, r) for z in bound(expr.diff(P, 2), lo, hi)])
    small = sum(map(min, terms))*lo*(1-hi)/2
    large = sum(map(max, terms))*hi*(1-lo)/2
    if not large >= small > 0:
        raise ArithmeticError("no quadratic drift")
    return {"p": rounded(lo, hi, 13), "rho": rounded(low, high, 12),
            "log_constant": rounded(1/large, 1/small, 8)}


def certificate():
    f, correct, a = polynomial("prefix")
    _, bad, b = polynomial("block")
    positive(a)
    positive(-b)
    positive(polynomial("priority")[2]-a)
    positive(polynomial("shuffle")[2]-b)
    positive(a-polynomial("shuffle")[2])
    for route in ROUTES:
        ff, t, g = polynomial(route)
        if sp.expand(ff-f) != 0 or sp.expand(t-P*f-P*(1-P)*g) != 0:
            raise ArithmeticError("different acceptance or drift")
        positive(t.diff(P))
        positive((t-f).diff(P))
    gain, loss = paired()
    if sp.expand(P*(1-P)*(gain-loss)-correct+bad) != 0:
        raise ArithmeticError("paired contrast")
    positive(gain.diff(P))
    positive(-loss.diff(P))
    for expr in (a, b, polynomial("shuffle")[2]):
        if max(map(abs, bernstein(expr.diff(P)))) >= Q(2, 5):
            raise ArithmeticError("slope bound")
    report = {"fold": fold(a, b), "gain_floor": str(at(gain, 0)/at(gain+loss, 0))}
    endpoints = []
    for e in (0, 1):
        w = at(a, e)/at(a-b, e)
        g = (1-w)*a+w*b
        endpoints.append({"p": e, "rho": str(w), "slope": str(at(g.diff(P), e))})
    report["endpoints"] = endpoints
    roots = {}
    for route, expr, boxes in (
        ("shuffle", polynomial("shuffle")[2], [("0.05301839", "0.05301840")]),
        ("fold", polynomial("fold")[2], [("0.67970253", "0.67970254"), ("0.77225115", "0.77225116")]),
        ("one_third", sp.cancel((2*a+b)/(3*(1-P))), [("0.48925254", "0.48925255")]),
        ("acceptance_derivative", f.diff(P), [("0.49970840", "0.49970841")]),
    ):
        if sp.Poly(expr, P).count_roots(0, 1) != len(boxes):
            raise ArithmeticError("missing or extra roots")
        roots[route] = [rounded(*bracket(expr, Q(l), Q(h))) for l, h in boxes]
    report["zeros"] = roots
    speeds = {}
    for route, expr in (("shuffle", polynomial("shuffle")[2]), ("fold", polynomial("fold")[2]),
                        ("one_third", (2*a+b)/3)):
        speeds[route] = [rounded(*bound(sp.expand(P*(1-P)*expr.diff(P)), Q(l), Q(h)), places=7)
                         for l, h in roots[route]]
    report["interior_slopes"] = speeds
    report["coefficients_increasing"] = {name: [str(x) for x in sp.Poly(poly, P).all_coeffs()[::-1]]
                                          for name, poly in (("F", f), ("prefix", a), ("block", b))}
    return report


if __name__ == "__main__":
    print(json.dumps(certificate(), sort_keys=True, indent=2))
