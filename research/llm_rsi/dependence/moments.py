"""Exact moment certificates for a repeated verifier with unknown dependence."""

from fractions import Fraction as F
from functools import lru_cache
from math import comb

from ..admission.law import DELTA, NEG, POS, WIDTH

# 64-wise sharp independent-slate FP budget lies strictly between these rationals.
LOW, HIGH = F(1644903717657546, 10**18), F(1644903717657547, 10**18)
COST = F(1644, 10**6)
TICKS = 2**32
CASES = {99: (F(0), 12, 98), 195: (F(1, 200), 24, 193)}


def population(b):
    """Continuous moment boundary and a common conditional panel distribution."""
    a = NEG*(1-NEG)/b
    h = POS*(1-POS)/DELTA
    d = POS-NEG
    limit = d**2/((1-b-DELTA)*(a+h))
    t = NEG+d*a/(a+h)
    c = NEG-d*b/(1-b-DELTA)
    e = POS+d*DELTA/(1-b-DELTA)
    if not (0 < c < NEG < t < POS < e < 1):
        raise ArithmeticError("invalid common-atom distribution")
    q_bad, q_good = (NEG-c)/(t-c), (e-POS)/(e-t)
    if b/q_bad + DELTA/q_good != 1:
        raise ArithmeticError("common mass obstruction")
    for x, alt, q in ((NEG, c, q_bad), (POS, e, q_good)):
        if q*t+(1-q)*alt != x or q*(t-x)**2+(1-q)*(alt-x)**2 != limit*x*(1-x):
            raise ArithmeticError("latent moments")
    f = b/(limit*NEG*(1-NEG)+(NEG-c)**2)
    g = DELTA/(limit*POS*(1-POS)+(POS-e)**2)
    if f*(t-c)**2 + g*(t-e)**2 != 1 or f*(t-c)+g*(t-e) != 0:
        raise ArithmeticError("quadratics must meet tangentially")
    return limit, c, t, e


def moments(m, p, correlation):
    return m*p, m*p*(1-p)*(1+(m-1)*correlation)


def distribution(m, p, correlation, support):
    """Recover all three probabilities by integrating the quadratic Lagrange basis."""
    if len(set(support)) != 3 or any(type(k) is not int or k < 0 or k > m for k in support):
        raise ValueError("expected three distinct integer counts in [0,m]")
    mu, var = moments(m, p, correlation)
    probs = {}
    for k in support:
        i, j = [n for n in support if n != k]
        probs[k] = (var+(mu-i)*(mu-j))/((k-i)*(k-j))
    if min(probs.values()) < 0 or sum(probs.values()) != 1:
        raise ArithmeticError("impossible count law")
    if sum(x*k for k, x in probs.items()) != mu or sum(x*(k-mu)**2 for k, x in probs.items()) != var:
        raise ArithmeticError("moment mismatch")
    return probs


def impossibility(m):
    if m == 98:
        r, j, bad, good = F(0), 88, (12, 13), (0, 98)
    elif m == 194:
        r, j, bad, good = F(1, 200), 174, (23, 24), (193, 194)
    else:
        raise ValueError("no lower certificate for this panel size")
    f = distribution(m, NEG, r, (j, *bad))
    a = distribution(m, POS, r, (j, *good))
    slack = 1 - HIGH/f[j] - DELTA/a[j]
    if slack <= 0:
        raise ArithmeticError("count law does not separate the budgets")
    return {"bad": f, "good": a, "common_count": j, "contradiction": slack}


def quadratic(m, x, r, i, budget):
    mu, var = moments(m, x, r)
    normalizer = var+(mu-i)*(mu-i-1)
    return [budget*(k-i)*(k-i-1)/normalizer for k in range(m+1)]


@lru_cache
def thresholds(m):
    """Integer admission cutoffs for a uniform 32-bit coin, indexed by the middle count."""
    r, i, j = CASES[m]
    bad = quadratic(m, NEG, r, i, COST)
    good = quadratic(m, POS, r, j, DELTA)
    result = []
    for k in range(m+1):
        tick = 0 if k <= i else min(TICKS, int(TICKS*bad[k]))
        if not (1-good[k] <= F(tick, TICKS) <= bad[k]):
            raise ArithmeticError(f"quadratic bounds conflict at count {k}")
        result.append(tick)
    if result != sorted(result) or result[-1] != TICKS:
        raise ArithmeticError("invalid decision threshold")
    return tuple(result)


def independent_cost(m, p):
    """Expected votes before the earliest terminal decision on iid grades."""
    policy = thresholds(m)
    def pmf(t, k):
        return comb(t, k)*p**k*(1-p)**(t-k)
    a = sum(pmf(m, k)*policy[k] for k in range(m+1))/TICKS
    work = sum(pmf(t, k)*(policy[k+m-t]-policy[k])
               for t in range(m) for k in range(t+1))/TICKS
    return a, work


def certificate():
    if not 1-(1-LOW)**WIDTH < DELTA < 1-(1-HIGH)**WIDTH or COST >= LOW:
        raise ArithmeticError("false admission budget")
    limits = [population(b)[0] for b in (LOW, HIGH)]
    results = {}
    for m, (r, i, j) in CASES.items():
        witness = impossibility(m-1)
        bad, bad_calls = independent_cost(m, NEG)
        good, good_calls = independent_cost(m, POS)
        results[m] = {"correlation": str(r), "roots": [i, j], "thresholds": thresholds(m),
                      "excluded_calls": m-1, "common_count": witness["common_count"],
                      "positive_slack": str(witness["contradiction"]),
                      "bad": {k: str(x) for k, x in witness["bad"].items()},
                      "good": {k: str(x) for k, x in witness["good"].items()},
                      "iid_fp": float(bad), "iid_fn": float(1-good),
                      "iid_calls_given_wrong": float(bad_calls), "iid_calls_given_right": float(good_calls)}
    return {"limit": list(map(str, limits)), "panels": results}


if __name__ == "__main__":
    import json
    from .fragility import counterexamples
    print(json.dumps({**certificate(), "counterexamples": counterexamples()}, indent=2, sort_keys=True))
