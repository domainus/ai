"""Exact scalar five-visit law, pass-rate tiers and conditional alias moments."""

from fractions import Fraction as F
import json
from math import comb, prod

SEED_TAG = "c8-alias"
C = (1, 10)
HORIZON = 5


def word(code, c, n=HORIZON):
    """Probability and terminal 4w(1−w) for a path, least significant bit first."""
    exact(c)
    if not (type(n) is int and n >= 1 and type(code) is int and 0 <= code < 1 << n and c > 0):
        raise ValueError("invalid path or regularization")
    weight, w = F(1), F(1, 2)
    for t in range(1, n+1):
        high = code >> (t-1) & 1
        weight *= w if high else 1-w
        w = (t*w+c*high)/(t+c)
    return weight, 4*w*(1-w)


def predicted(c, n=HORIZON):
    if type(c) is not int or c < 1 or type(n) is not int or n < 1:
        raise ValueError("positive integer c and horizon required")
    h = prod(1-F(c, t+c)**2 for t in range(1, n+1))
    exclusive = prod(1-F(1, 2*comb(t+c-1, c)) for t in range(2, n+1))
    return h, exclusive


def exact(*values):
    if any(type(v) not in (int, F) for v in values):
        raise TypeError("threshold decisions require integers or Fractions")


def exponents(r, s, n, c):
    exact(r, s, c)
    if not (0 < r <= 1 and 0 <= s <= 1 and type(n) is int and n >= 1 and c > 0):
        raise ValueError("invalid tier law")
    series = sum((1-r)**j for j in range(n))
    return c*r*series, c*(r-s)*series


def live_sets(rates, n, c):
    """Enumerate exact winning tier and nonempty live sets for a finite support."""
    exact(c, *rates)
    if not rates or len(rates) > 16 or any(not 0 <= v <= 1 for v in rates) or not max(rates):
        raise ValueError("small positive support required")
    outcome = []
    for r in sorted(set(rates)-{0}, reverse=True):
        d = exponents(r, r, n, c)[0]
        if d <= 1:
            if r == max(rates):
                outcome.append((r, tuple(i for i, v in enumerate(rates) if v)))
            continue
        eligible = [i for i, v in enumerate(rates) if v <= r and exponents(r, v, n, c)[1] < 1]
        for k in range(1, 1 << len(eligible)):
            active = tuple(i for j, i in enumerate(eligible) if k >> j & 1)
            if any(rates[i] == r for i in active):
                outcome.append((r, active))
    return outcome


def certificate():
    result = {}
    for c in C:
        distribution = [word(i, c) for i in range(2**HORIZON)]
        h = sum(p*z for p, z in distribution)
        same = distribution[0][0]+distribution[-1][0]
        if sum(p for p, _ in distribution) != 1 or predicted(c) != (h, same):
            raise ArithmeticError("enumeration disagrees with moment prediction")
        if h != F(comb(HORIZON+2*c, c), comb(2*c, c)*comb(HORIZON+c, c)):
            raise ArithmeticError("finite product")
        result[str(c)] = {"H": str(h), "same": str(same), "limit_H": str(F(1, comb(2*c, c))),
                          "path_mass": [str(p) for p, _ in distribution]}
    rates = tuple(map(F, (".9", ".9", ".81", ".8", "0")))
    return {"scalar": result, "example_rates": list(map(str, rates)),
            "example_supports": [[str(r), list(t)] for r, t in live_sets(rates, 1, 10)]}


if __name__ == "__main__":
    print(json.dumps(certificate(), sort_keys=True, indent=2))
