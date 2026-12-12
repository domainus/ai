"""Exact witnesses and upper bounds for the largest tolerable shared-grade rate."""

from fractions import Fraction as F
from functools import lru_cache
from math import comb

from .law import DELTA, NEG, POS, WIDTH, certificate, probability

SCALE = 10**10
# A decimal enclosure of 1 - 0.9^(1/64). Check both sides by exact powers below.
B_LO = F(1644903717657546, 10**18)
B_HI = B_LO + F(1, 10**18)


@lru_cache
def independent(m):
    def mass(p, k):
        return comb(m, k)*p**k*(1-p)**(m-k)
    return tuple((mass(POS, k), mass(NEG, k)) for k in range(m+1))


def optimize(m, rho, budget, power_at):
    """Fractional knapsack on counts 1…m. Bound omitted count zero by its likelihood ratio."""
    items = []
    for k, (good, bad) in enumerate(independent(m)[1:], 1):
        t = (1-power_at)*good + (power_at*POS if k == m else 0)
        f = (1-rho)*bad + (rho*NEG if k == m else 0)
        items.append((t/f, k, t, f))
    left, power = budget, 0
    rule = [F(0)]*(m+1)
    for slope, k, t, f in sorted(items, reverse=True):
        rule[k] = min(1, left/f)
        power += rule[k]*t
        left -= rule[k]*f
        if not left:
            break
    if left or slope < F(3, 28)/(1-rho):
        raise ArithmeticError("zero count cannot be discarded by this certificate")
    # Independent dual inequality. Any randomized full-grade rule with FP <= budget obeys it.
    dual = budget*slope + sum(max(0, t-slope*f) for _, _, t, f in items)
    if power != dual:
        raise ArithmeticError("dual bound does not match allocation")
    return power, rule, slope


def rates(rule, rho):
    independent_good, independent_bad = zip(*independent(len(rule)-1))
    if rule[0] != 0:
        raise ValueError("witness must reject zero middle votes")
    def chance(q, vector):
        return (1-rho)*sum(x*y for x, y in zip(rule, vector, strict=True)) + rho*q*rule[-1]
    return chance(POS, independent_good), chance(NEG, independent_bad)


def bracket(m):
    """Bracket by explicit feasible and infeasible certificates, with no monotonicity shortcut."""
    if type(m) is not int or m < 5:
        raise ValueError("panels below five are already excluded")
    def optimum(r, b):
        # Either endpoint on true positives gives a necessary condition at false rate r.
        return optimize(m, r, b, F(0) if m <= 7 else r)
    low, high = 0, 12*SCALE//100
    while high - low > 1:
        x = (low + high) // 2
        power, _, _ = optimum(F(x, SCALE), B_LO)
        if power >= 1-DELTA:
            low = x
        else:
            high = x
    r, s = F(low, SCALE), F(high, SCALE)
    _, rule, _ = optimum(r, B_LO)
    for endpoint in (F(0), r):
        t, f = rates(rule, endpoint)
        if t < 1-DELTA or 1-(1-f)**WIDTH > DELTA:
            raise ArithmeticError(f"no feasible witness at {r}")
    bound, _, price = optimum(s, B_HI)
    if bound >= 1-DELTA:
        raise ArithmeticError(f"upper rate {s} not excluded")
    return {"calls": m, "feasible": str(r), "excluded": str(s),
            "accept_counts": [k for k, x in enumerate(rule) if x == 1],
            "coin": {str(k): str(x) for k, x in enumerate(rule) if 0 < x < 1},
            "dual_price": str(price), "power_bound": str(bound),
            "power_at": "zero" if m <= 7 else "upper"}



def coefficients(v, n):
    """Coefficients in t=p/(1-p) after multiplying normalized gain by (1+t)^(n-2)."""
    m = n - 2
    return [(v.a-v.f)*sum(comb(j, k)*(1-v.f)**(j-k)*(1-v.a)**k*comb(m-j, i-k)
                          for j in range(m+1) for k in range(min(i, j)+1))
            for i in range(m+1)]


def tradeoff():
    from .law import SHARED, TIE, make_channel
    short = make_channel(5, 4, SHARED)
    robust = make_channel(25, 14, SHARED, TIE)
    if not (short.a > robust.a and short.f > robust.f):
        raise ArithmeticError("rejection order")
    crossings = {}
    for n in range(2, 11):
        values = [x-y for x, y in zip(coefficients(robust, n), coefficients(short, n), strict=True)]
        signs = [v > 0 for v in values]
        if not all(values) or signs != [n == 10] + [True]*(n-2):
            raise ArithmeticError("unexpected sign sequence")
        if 2 < n < 10:
            def sign(p):
                return sum(x*p**j*(1-p)**(n-2-j) for j, x in enumerate(values))
            a, b = 0, SCALE
            while b-a > 1:
                m = (a+b)//2
                if sign(F(m, SCALE)) < 0:
                    a = m
                else:
                    b = m
            if not sign(F(a, SCALE)) < 0 < sign(F(b, SCALE)):
                raise ArithmeticError("unresolved crossing")
            crossings[str(n)] = [str(F(a, SCALE)), str(F(b, SCALE))]
    return crossings


def profile():
    if not 1-(1-B_LO)**WIDTH < DELTA < 1-(1-B_HI)**WIDTH:
        raise ArithmeticError("bad false-positive enclosure")
    limit = [DELTA + POS/NEG*b for b in (B_LO, B_HI)]
    # A finite witness close to the infinite-compute barrier using just a strict majority.
    r, theta = F(1119, 10000), F(11758, 100000)
    for endpoint in (0, r):
        good, bad = (probability(p, 128, 65, endpoint, theta) for p in (POS, NEG))
        if good < 1-DELTA or 1-(1-bad)**WIDTH > DELTA:
            raise ArithmeticError("majority witness failed")
    return {**certificate(), "crossings": tradeoff(), "limit": list(map(str, limit)),
            "brackets": [bracket(m) for m in (*range(5, 26), 32, 40, 48, 64, 80, 128)]}


if __name__ == "__main__":
    import json
    print(json.dumps(profile(), indent=2, sort_keys=True))
