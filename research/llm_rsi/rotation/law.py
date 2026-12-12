"""An eight-code redescription of the same marginal 195-call channel."""

from fractions import Fraction as F
import json

from ..dependence.panels import BAD, CUTS, GOOD, ROBUST, TICKS, rate

A, FP = ROBUST.a, ROBUST.f
B = BAD[174]
HOT = {174: 8*B, 24: BAD[24]-7*B, 25: BAD[25]}
COLD = {174: F(0), 24: BAD[24]+B, 25: BAD[25]}
P, H, C, N = F(1, 100), 5, 10, 8


def pass_any(f, n):
    return 1-(1-f)**n


def safe_width(m):
    """Largest N with 10·P(any false pass) <= 1 on the worst residue."""
    if type(m) is not int or m not in range(1, 9):
        raise ValueError("expected 1..8 shifts")
    f = 8*FP/m
    n = 0
    while C*pass_any(f, n+1) <= 1:
        n += 1
    return n


def first_wrong(p, w, visits, n=N):
    z = A*p+w
    return w*(1-(1-z)**(visits*n))/z if z else 0


def two_errors(persistent, *, p=P, h=H, c=C, n=N):
    w = FP*(1-p)
    skip = (1-A*p-w)**n
    total = 0
    for t in range(1, h):
        q = t*p/(t+c)
        b = FP*(t*(1-p)+8*c)/(t+c) if persistent else FP*(1-q)
        total += skip**(t-1)*first_wrong(p, w, 1, n)*first_wrong(q, b, h-t, n)
    return total


def selected(p, w, n, a=A):
    """Validity and acceptance, including the first rejected fallback. Scalar or array."""
    skip = 1-a*p-w
    first = sum(skip**j for j in range(n))
    return a*p*first+p*(1-a)*skip**(n-1), (a*p+w)*first


def certificate():
    if not (all(sum(d.values()) == 1 and min(d.values()) >= 0 for d in (HOT, COLD))
            and all(HOT[k]+7*COLD[k] == 8*v for k, v in BAD.items())
            and CUTS[24] == CUTS[25] == 0 and 0 < CUTS[174] <= TICKS
            and rate(HOT) == 8*FP < A == rate(GOOD) and rate(COLD) == 0):
        raise ValueError("wrong panel decomposition")
    widths = []
    for m, expected in enumerate((7, 15, 23, 31, 40, 48, 56, 64), 1):
        n = safe_width(m)
        f = 8*FP/m
        below, above = (C*pass_any(f, i) for i in (n, n+1))
        if not (n == expected and below <= 1 < above):
            raise ValueError("wrong threshold")
        widths.append(dict(m=m, width=n, at_width=float(below), next_width=float(above)))
    fixed, fresh = two_errors(True), two_errors(False)
    if not (abs(fixed-F("0.00903981")) < F(5, 10**9)
            and abs(fresh-F("0.00146765")) < F(5, 10**9) and fixed > 6*fresh):
        raise ValueError("wrong short-horizon prediction")
    return {"a": str(A), "f": str(FP), "hot": {str(k): str(v) for k, v in HOT.items()},
            "cold": {str(k): str(v) for k, v in COLD.items()}, "widths": widths,
            "two_errors": {"fixed": float(fixed), "rotate": float(fresh), "ratio": float(fixed/fresh)}}


if __name__ == "__main__":
    print(json.dumps(certificate(), indent=2, sort_keys=True))
