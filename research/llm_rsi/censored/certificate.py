"""Rational checks of list allocations, ordered information and bonus thresholds."""

from fractions import Fraction as Q
from functools import cache
from itertools import accumulate, combinations
import json
from math import isqrt, prod

UNIT = 10**32


def weak(total, q):
    if q == 1:
        yield (total,)
    else:
        for k in range(total+1):
            for row in weak(total-k, q-1):
                yield (k, *row)


def complete(masses, n):
    """Enumerate all subset inequalities, without sorting."""
    return min([Q(1)]+[n*sum(s)/(m-1) for m in range(2, len(masses)+1)
                        for s in combinations(masses, m)])


def feasible(p, n):
    q = len(p)
    rate = complete(p, n)
    counts = [n*x for x in p]
    owed = (q-1)*rate
    core = []
    for a in counts:
        core.append(min(owed, a, rate))
        owed -= core[-1]
    omission = [rate-x for x in core]
    residual = [a-w for a, w in zip(counts, core)]
    assert owed == 0 and min(omission+residual) >= 0 and sum(omission) == rate
    assert sum(residual) == n-(q-1)*rate
    if rate < 1:
        assert sum(x > 0 for x in residual) < q-1
    if sum(residual):
        for i in range(q):
            inclusion = rate-omission[i]
            fillers = rate*(n-q+1)+(1-rate)*n
            assert (inclusion+fillers*residual[i]/sum(residual))/n == p[i]
    else:
        assert all(w/n == x for w, x in zip(core, p))
    return rate


def placement(masses, n):
    """Integrate systematic points over the exact intervals where counts are constant."""
    q = len(masses)
    order = sorted(range(q), key=masses.__getitem__, reverse=True)
    cuts = list(accumulate(n*masses[i] for i in order))
    changes = sorted({Q(0), Q(1), *(x % 1 for x in cuts)})
    seen = [Q(0)]*q
    total = [Q(0)]*q
    missing = set()
    for a, b in zip(changes, changes[1:]):
        z = [0]*q
        for k in range(n):
            label = next(i for i, stop in enumerate(cuts) if a+k < stop)
            z[order[label]] += 1
        missing.add(z.count(0))
        for i in range(q):
            seen[i] += (b-a)*(z[i] >= 1)
            total[i] += (b-a)*z[i]
    assert all(x == n*p and s == min(1, x) for p, x, s in zip(masses, total, seen))
    assert max(missing)-min(missing) <= 1
    return sorted(missing)


@cache
def log_bounds(a, b):
    """Outward enclosure of log(a/b) via the odd series at (a-b)/(a+b)."""
    if not a >= b > 0:
        raise ValueError("expected a ratio at least one")
    x = Q(a-b, a+b)
    y, low = x, Q(0)
    for j in range(112):
        low += 2*y/(2*j+1)
        y *= x*x
    return low, low+2*y/(225*(1-x*x))


@cache
def roots(x):
    n = isqrt(x*UNIT**2)
    return Q(n, UNIT), Q(n+1, UNIT)


@cache
def paired(metric, b, r):
    if metric == "kl":
        return tuple(r*x for x in log_bounds(b+r, b))
    if metric == "hellinger":
        a, z = roots(b*(b+r))
        return 2*(2*b+r-2*z), 2*(2*b+r-2*a)
    raise ValueError("unknown metric")


def loss(q, m, metric, r):
    """Loss times the suggestion denominator, with favorite identified."""
    if m <= 1:
        return Q(0), Q(0)
    a, b = paired(metric, 1, r)
    x, y = paired(metric, m, r)
    return m*((q-1)*a-(q-m)*y), m*((q-1)*b-(q-m)*x)


def floor12(pair):
    a, b = (10**12*x//1 for x in pair)
    assert a == b
    return a


def info_checks():
    points = 0
    for metric in ("kl", "hellinger"):
        for q in range(3, 17):
            for r in (1, 2, 5):
                rows = [loss(q, m, metric, r) for m in range(q+1)]
                for m in range(1, q):
                    assert rows[m+1][0]+rows[m-1][0] > 2*rows[m][1]
                    points += 1
                # If the favorite is hidden, splitting it off can only help.
                for c in (0, 4, 29, 101):
                    for m in range(1, q):
                        combined = (m+1)*(q-m-1)*paired(metric, m+1+c, r)[1]
                        split = ((q-1)*paired(metric, 1+c, r)[0]
                                 +m*(q-m)*paired(metric, m, r)[0])
                        assert split > combined
                        points += 1
    return points


def slope(m, groups):
    a, b = log_bounds(m+2, m)
    bounds = groups*(2-m*b), groups*(2-m*a)
    assert 5 < bounds[0] <= bounds[1] < 6
    return floor12(bounds)


def example():
    p = (Q(8, 15),)+(Q(1, 15),)*7
    tau = feasible(p, 8)
    assert tau == Q(28, 45) and placement(p, 8) == [3, 4]
    prob = 40320*prod(p)+20160*sum((1-v)*prod(p)/v for v in p)
    # Exactly seven or eight labels under iid, counted independently by conditioning on support.
    seen = {}
    for m in range(1, 9):
        for support in combinations(range(8), m):
            seen[support] = sum(p[i] for i in support)**8-sum(
                seen[sub] for j in range(1, m) for sub in combinations(support, j))
    assert sum(seen.values()) == 1 and sum(v for k, v in seen.items() if len(k) >= 7) == prob
    result = {"complete": {"reveal": str(tau), "iid": str(prob), "spread": "0"}}
    for metric in ("kl", "hellinger"):
        full = [7*(7*paired(metric, 1, 2)[i]+paired(metric, 5, 2)[i]) for i in (0, 1)]
        data = {}
        for route, law in (("spread", {3: Q(11, 15), 4: Q(4, 15)}),
                           ("reveal", {1: tau, 7: 1-tau})):
            assert sum(law.values()) == 1 and sum(m*z for m, z in law.items()) == Q(49, 15)
            pair = [sum(z*loss(8, m, metric, 2)[i] for m, z in law.items())/full[1-i] for i in (0, 1)]
            data[route] = floor12(pair)
        assert data["spread"] < data["reveal"]
        result[metric+"_loss_floor_1e12"] = data
    return result


def certificate():
    checks = 0
    for q in range(3, 7):
        for n in (q-1, q, q+1):
            for row in weak(6, q):
                p = tuple(Q(w, 6) for w in row)
                feasible(p, n)
                placement(p, n)
                checks += 1
    return {"allocations": checks, "information_inequalities": info_checks(),
            "threshold_floor_1e12": {str(b): slope(7, b) for b in (22, 23)}, "example": example()}


if __name__ == "__main__":
    print(json.dumps(certificate(), sort_keys=True, indent=2))
