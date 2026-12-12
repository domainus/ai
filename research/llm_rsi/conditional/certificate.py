"""Finite rational checks for the conditional-credit boundary and design."""

from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path

from ..records import load
from . import law, optimum


def require(test):
    if not test:
        raise ArithmeticError("failed exact check")


def balance_examples():
    # In two dimensions balanced laws necessarily have equal opposite masses.
    g = {(1, 1): 4, (-1, -1): 4, (1, -1): 0, (-1, 1): 4}
    low = min(Q(g[x]+g[-x[0], -x[1]], 2) for x in g)
    require(low == 2 and min(g.values()) == 0)
    edges = tuple(combinations(range(4), 2))
    stars = {tuple(1 if i in edge else -1 for edge in edges) for i in range(4)}
    require(len(stars) == 4 and not any(map(sum, zip(*stars))))
    moments = {z: sum(z)**2+6*(z not in stars) for z in product((-1, 1), repeat=6)}
    pair = min(Q(g+moments[tuple(-a for a in z)], 2) for z, g in moments.items())
    require(pair == 3 and sum(moments[z] for z in stars) == 0)
    return {"asymmetric": int(low), "star_min": 0, "star_pair_min": int(pair)}


def mixed_checks():
    """Rational lower Taylor bound and mixed-list cost on a simplex mesh."""
    base, count = Q(65, 64), 0
    # log(base) >= 1/65. Along the segment u_i(t) >= base**(-H) u_i.
    for h, b in product((1, 2, 4), (1, 2, 3)):
        H = b*h
        for i, j in product(range(1, 11), repeat=2):
            p, q = Q(i, 21), Q(j, 21)
            u = p/(p+q)
            require((p**b+q**b)*u*(1-u) >= (1-max(p, q)-b*(1-p-q))/2**b)
            for delta in range(-H, H+1):
                # Normalise the second rival's change to zero by translation.
                # Multiply the Taylor bound on F by eta. For the left log use
                # the midpoint formula below after cancelling the linear term.
                ratio = (1-u+u*base**delta)**u.denominator/base**(u.numerator*delta)
                left = 2*(ratio-1)/(ratio+1)/u.denominator
                right = (delta**2*u*(1-u))/(2*65**2*base**(2*H))
                require(ratio >= 1 and left >= right)
                count += 1
    return count


def check_budget(b, h, v):
    frontier = optimum.frontier(b, h, v)
    for s, value in frontier.items():
        k = (b-s)//2
        w = optimum.totals(b, h, v, k)
        require(min(w.values()) > 0 and sum(w.values()) == 1)
        require(all(type(a) is type(d) is int and 0 <= a <= k*h and 0 <= d <= (b-k)*h for a, d in w))
        require(sum(a*p for (a, _), p in w.items()) == k)
        require(sum(d*p for (_, d), p in w.items()) == b-k)
        require(sum((a+d-b)**2*p for (a, d), p in w.items()) <= v)
        require(sum((a-d)**2*p for (a, d), p in w.items()) == value)
        if h == 1 or not k or not v:
            continue
        x = optimum.inverse(v, h)
        require(optimum.phi(x, h) == v)
    return len(frontier)


def support_planes(b, h, k, x):
    """Check the two integer tangent lines and pointwise quadratic certificate."""
    j, l = x//1, x//(h-1)
    count = 0
    for a, d in product(range(h*k+1), range(h*(b-k)+1)):
        t, w = a+d-b, Q(a, h*k)
        minor = -(2*j+1)*t-j*(j+1)
        major = (2*l+1)*t-l*(l+1)
        require(t*t >= w*minor+(1-w)*major)
        require((a-d)**2 <= (b+t)**2-4*a*(b+t-h*k))
        require((a-d)**2 <= h*k*a+h*(b-k)*d)
        count += 1
    return count


def reliable_checks():
    # Check all reliable extremal count pairs, including negative signs,
    # and a lower certificate supported on nonnegative counts or the fair pair.
    count = 0
    for b, h, v in product(range(2, 13), range(2, 6), (0, Q(7, 3), 30)):
        g = optimum.frontier(b, h, v)
        e = b%2
        for fraction, mu in product((Q(1, 8), Q(2, 3), 1), (Q(e, b), Q(3, 4), 1)):
            R = e+fraction*(min(g.values())-e)
            t, cost = optimum.reliable(b, h, v, R, mu)
            extra = {s: max(Q(0), R+t*s-s*s) for s in range(-b, b+1, 2)}
            require(all(s*s+v <= g[abs(s)] for s, v in extra.items()))
            require(-optimum.upper({s: -v-s*s for s, v in extra.items()}, Q(0)) >= R)
            require(max(optimum.upper(extra, b*Q(mu)), max(y for s, y in extra.items() if s >= b*mu)) == cost)
            if t == -Q(R-e, b):
                require(cost == (1-mu)*(R-e))
            else:
                require(any(s and g[s] == R-t*s for s in g))
                require(cost == optimum.upper({s: extra[s] for s in g}, b*Q(mu)))
            count += 1
    return count


def moment(law, k):
    return sum(y**k*p for y, p in law.items())


def order_checks():
    checked = 0
    for c in range(185):
        for yes in range(c+1):
            s = 2*yes-c
            expected = max(s*s, Q(c*c, 8))
            thirds = []
            for rule in law.RULES:
                w = law.credit(rule, yes, c-yes)
                require(min(w.values()) > 0 and moment(w, 0) == 1)
                require(moment(w, 1) == s and moment(w, 2) == expected)
                require(all(abs(x-s) <= 2*min(yes, c-yes) and (x-s)%2 == 0 for x in w))
                thirds.append(moment(w, 3))
                checked += 1
            require(thirds == sorted(thirds))
    return checked


def reversal():
    out = {}
    for gap in (-180, 0, 180):
        cells = []
        for rule in ("down", "up"):
            weights = law.credit(rule, 8, 8)
            odds = {x: Q(65, 64)**(gap+x) for x in weights}
            cells.append((sum(p*odds[x] for x, p in weights.items()),
                          sum(p*odds[x]/(1+odds[x]) for x, p in weights.items())))
        ((a, p), (b, q)) = cells
        require(a < b and (p > q if gap == 0 else p < q))
        out[str(gap)] = {rule: [int(x*10**12) for x in row]
                         for rule, row in zip(("down", "up"), cells)}
    return out


def certificate():
    budgets = [0, Q(1, 4), 2, Q(13, 2), 16, 768]
    profiles = sum(check_budget(b, h, v)
                   for b, h, v in product(range(1, 17), range(1, 10), budgets))
    planes = sum(support_planes(b, h, k, x)
                 for b, h in product(range(2, 11), range(2, 6))
                 for k in range(1, b//2+1)
                 for x in (0, Q(1, 2), 1, 2, Q(7, 2), b))
    table = {}
    for b in law.SIZES:
        thirds = []
        for rule in law.RULES:
            w = law.distribution(rule, b)
            m = [moment(w, k) for k in range(4)]
            require(m[:3] == [1, 0, Q(b*b, 8)])
            thirds.append(m[-1])
            table[f"{rule}_{b}"] = {"moments": list(map(str, m)), "law": {str(x): str(p) for x, p in w.items()}}
        require(thirds[0] < thirds[1] < thirds[2])
    trade = {str(v): str(min(optimum.frontier(16, 8, v).values())) for v in budgets}
    slope, cost = optimum.reliable(16, 2, 0, 40)
    even = optimum.upper({s: Q(max(0, 40-s*s)) for s in range(-16, 17, 2)}, Q(12))
    require((slope, cost, even) == (Q(-5, 2), 10, Q(72, 7)))
    return {"balanced": balance_examples(), "potential": mixed_checks(), "totals": profiles,
            "planes": planes, "reliable": reliable_checks(), "b16_h8": trade,
            "b16_h2_costs": [str(cost), str(even)], "grade_counts": order_checks(),
            "odds_probability_floor_1e12": reversal(), "panels": table}


if __name__ == "__main__":
    require(load(Path(__file__).with_name("certificate.json")) == certificate())
    print("Conditional-credit certificate reproduced.")
