"""Rational certificates for CYCLE1.md. Run python -m research.llm_rsi.certificate."""

import json
from fractions import Fraction as F
from math import comb

import sympy as sp

from .law import ALPHA, FIXED, project, step, winner

P = sp.Symbol("p")
SCALE = 10**40


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def polynomial(expression):
    return sp.Poly(sp.cancel(expression), P, domain=sp.QQ)


def bernstein(poly):
    """Coefficients on [0,1], converting each monomial exactly."""
    n = poly.degree()
    return [sum(poly.nth(i) * comb(j, i) / comb(n, i) for i in range(j + 1))
            for j in range(n + 1)]


def decreasing(poly):
    b = bernstein(poly)
    require(all(x > y for x, y in zip(b, b[1:])), "not strictly decreasing")


def isolate(poly, intervals):
    """Sturm root count plus rational signed endpoints. No float roots."""
    require(poly.count_roots(0, 1) == len(intervals), "incorrect number of roots")
    for lo, hi in intervals:
        require(poly.eval(lo) * poly.eval(hi) < 0, "root not bracketed")
    require(all(b < c for (_, b), (c, _) in zip(intervals, intervals[1:])), "overlap")
    return [[str(x) for x in pair] for pair in intervals]


def bracket(digits):
    lo = F(digits)
    return lo, lo + F(1, 10 ** len(digits.split(".")[1]))


def gain(n):
    q, _ = winner(P, n)
    return polynomial((q - P) / (P * (1 - P)))


def search():
    g = {n: gain(n) for n in range(2, 9)}
    require(g[2].as_expr() == sp.Rational(87, 256), "N=2")
    require(min(bernstein(g[3])) > 0, "N=3")
    require(max(bernstein(g[4] - g[3])) < 0, "N=3 to 4")
    for n in 4, 5, 6, 8:
        decreasing(g[n])
    require(g[6].eval(0) < 0 and g[8].eval(0) < -F(8, 25), "uniform reversal")
    require(FIXED.c * FIXED.f < FIXED.a * FIXED.d
            and (FIXED.a - FIXED.c) * (1 - FIXED.f) >
            (FIXED.f - FIXED.d) * (1 - FIXED.a), "middle grade must be best")
    return {
        "peak_switch_3_to_2": isolate(g[3] - g[2], [bracket("0.18931")]),
        "ranked_4": isolate(g[4], [bracket("0.72379977")]),
        "ranked_5": isolate(g[5], [bracket("0.22150832")]),
        "gain_bernstein": {n: list(map(str, bernstein(poly))) for n, poly in g.items()},
    }


def stationary():
    g = gain(8)
    h = polynomial(P * g.as_expr())
    decreasing(h)
    boundary = 1 / (1 - h.eval(1))
    drift = polynomial(1 - ALPHA + ALPHA * h.as_expr())
    require(F("0.52592990") < boundary < F("0.52592991"), "wrong critical mix")
    roots = isolate(drift, [bracket("0.47598046")])
    for p in (0., 0.2, 0.5, 0.99):
        for _ in range(150):
            p = project(p, winner(p, 8, FIXED.floating())[0])
        require(0.47598046 < p < 0.47598047, "fixed point iteration")
    return {"interior": roots, "critical_alpha": str(boundary)}


LOW = bracket("0.322717371170840")
MID = bracket("0.820151050725490")


def on_line(p):
    return (p + ALPHA - 1) / ALPHA


def bound(state, upper, *, cap=False):
    """Round outwards after exact evaluation. Both coordinates are isotone."""
    out = step(*state, cap=cap)
    sign = -1 if upper else 1
    return tuple(F(sign * (sign * x * SCALE // 1), SCALE) for x in out)


def reaches(state, *, high, caps=0):
    # Upper enclosure to certify a low limit, lower enclosure for a high one.
    for _ in range(caps):
        state = bound(state, not high, cap=True)
    for k in range(251):
        if high and state[0] > MID[1] and state[1] > on_line(MID[1]):
            return k
        if not high and state[0] < MID[0] and state[1] < on_line(MID[0]):
            return k
        state = bound(state, not high)
    raise ArithmeticError("failed to enter a certified basin")


def feedback():
    # On the fixed-point line, u and r have degree <=2, hence Q has degree <=15.
    points = []
    for i in range(16):
        y = F(i, 15)
        p = 1 - ALPHA + ALPHA * y
        points.append((p, step(p, y)[1]))
    q = sp.interpolate(points, P)
    residual = 1 - ALPHA + ALPHA * q - P
    poly = polynomial(residual / (1 - P))
    roots = isolate(poly, [LOW, MID])
    require(LOW[0] > 1 - ALPHA and poly.eval(0) > 0 and poly.eval(1) > 0, "end signs")
    require(sp.gcd(poly, poly.diff()).degree() == 0, "non-simple equilibria")
    separatrix = bracket("0.85289934")
    witness = [reaches((p, F(1, 2)), high=high) for p, high in zip(separatrix, (False, True))]
    # Two consecutive caps fail and three suffice at the lower equilibrium.
    low_witness = [reaches((LOW[1], on_line(LOW[1])), high=False, caps=k) for k in range(3)]
    high_witness = reaches((LOW[0], on_line(LOW[0])), high=True, caps=3)
    # Four do not work uniformly. Five reach the high basin even from the minimum state.
    for k in range(5):
        reaches((F(0), F(0)), high=False, caps=k)
    reaches((F(0), F(0)), high=True, caps=5)
    return {"interior": roots, "basin_at_d_1_4": list(map(str, separatrix)),
            "ranked_steps_to_witness": witness, "caps_from_low": [*low_witness, high_witness],
            "uniform_initial_caps": 5}


def certificate():
    return {"search": search(), "stationary": stationary(), "feedback": feedback()}


if __name__ == "__main__":
    print(json.dumps(certificate(), indent=2, sort_keys=True))
