"""Rational checks of the finite-exposure probabilities and extinction barriers."""

from fractions import Fraction as F
import json
from math import factorial, lcm

from ..dependence.panels import ROBUST

P = F(1, 10**5)
WIDTHS = (60, 61, 64, 65)
VISITS = 7


def first_change(n, p=P, visits=VISITS, v=ROBUST):
    """First admission is wrong and occurs within the visit budget."""
    z = p*v.a+(1-p)*v.f
    return (1-p)*v.f*(1-(1-z)**(n*visits))/z if z else F(0)


def slate(q, n, v=ROBUST):
    z = q*v.a+(1-q)*v.f
    s = sum((1-z)**i for i in range(n))
    probs = (v.f*(1-q)*s, (1-z)**n, v.a*q*s)
    if sum(probs) != 1 or min(probs) < 0:
        raise ArithmeticError("invalid slate law")
    return probs


def first_exposure(n, b):
    """Mass of 2U−K >= ceil(B/10) with score −1,0,1 at validity 1/16."""
    pmf = slate(F(1, 16), n)
    den = lcm(*(r.denominator for r in pmf))
    weights = [int(r*den) for r in pmf]
    row = [1]
    for _ in range(b):
        new = [0]*(len(row)+2)
        for i, mass in enumerate(row):
            for j, weight in enumerate(weights):
                new[i+j] += mass*weight
        row = new
    if sum(row) != den**b:
        raise ArithmeticError("convolution lost mass")
    return F(sum(row[b+(b+9)//10:]), den**b)


def pulse(n):
    cells = {60: 512, 112: 64, 113: 64}
    table, lo, hi = {}, F(1), F(1)
    for b, count in cells.items():
        hit = first_exposure(n, b)
        scale = 10**22
        low = F(int(hit*scale), scale)
        lo *= low**count
        hi *= (low+F(1, scale))**count
        table[b] = float(hit)
    if n == 8 and not lo > F(99, 100) or n == 7 and not hi < F(99, 100):
        raise ArithmeticError("exposure threshold")
    return {"by_batch": table, "joint": float((lo+hi)/2), "width_of_enclosure": float(hi-lo)}


def barriers():
    d = {n: 10*(1-(1-ROBUST.f)**n) for n in (64, 65)}
    if not 1-F(1, 1900) < d[64] < 1 < d[65] or 650/(d[65]-1) >= 45533:
        raise ArithmeticError("wrong critical exponent")
    if not sum(F(90**k, factorial(k)) for k in range(125)) > F(10**40+9, 9):
        raise ArithmeticError("harmonic sum bound")
    if not 1/(1-F(90, 1900)) < F(105, 100) or F(105, 100)*10*90*64 != 60480:
        raise ArithmeticError("finite-horizon exponent")
    if 99999**60480*100 <= 54*100000**60480 or 99999**45533*100 <= 63*100000**45533:
        raise ArithmeticError("rare-event lower bound")
    return {"cF": {n: float(z) for n, z in d.items()},
            "through_10^40_64_lower": 0.54, "extinction_65_lower": 0.63}


def certificate():
    rates = {n: first_change(n) for n in WIDTHS}
    if not rates[60] < F(1, 2) < rates[61] < rates[64] < rates[65]:
        raise ArithmeticError("first wrong movement crossing")
    return {"a": str(ROBUST.a), "f": str(ROBUST.f), "barriers": barriers(),
            "seven_visits": {k: float(v) for k, v in rates.items()},
            "first_exposure": {n: pulse(n) for n in (7, 8)}}


if __name__ == "__main__":
    print(json.dumps(certificate(), sort_keys=True, indent=2))
