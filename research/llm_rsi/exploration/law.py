"""Exact support, accuracy and error budgets for an exposed local decision."""

from fractions import Fraction as F
import json
from math import comb

from ..dependence.panels import ROBUST
from ..dependence.moments import COST
from ..law import Channel

UNIFORM = F(1, 8)
WORST = Channel(0, F(9, 10), 0, COST)
TARGET = F(99, 100)


def exposure(p, eta, n, v=ROBUST):
    """Return correct admitted mass, total admitted mass and geometric sum."""
    if not (0 <= p <= 1 and 0 <= eta <= 1 and 0 <= v.f < v.a <= 1 and v.c == v.d == 0):
        raise ValueError("require probabilities and an informative binary rule")
    if type(n) is not int or n < 1:
        raise ValueError("positive integer width required")
    q = (1-eta)*p + eta*UNIFORM
    z = q*v.a+(1-q)*v.f
    s = (1-(1-z)**n)/z if z else n
    return q*v.a*s, z*s, s


def projection(p, eta, n, v=ROBUST, *, alpha=1, beta=F(1, 2)):
    """Return the population optimum, contraction coefficient c and injected error b."""
    if not (0 <= alpha <= 1 and beta > 0):
        raise ValueError("invalid mixture or regularization")
    good, total, s = exposure(p, eta, n, v)
    denominator = beta+1-alpha+alpha*total
    new = (beta*p+1-alpha+alpha*good)/denominator
    c = 1-(beta+alpha*s*v.f*(1-eta))/denominator
    b = (1-UNIFORM)*alpha*s*v.f*eta/denominator
    if all(isinstance(x, (int, F)) for x in (p, eta, v.a, v.f, alpha, beta)):
        if 1-new != (1-c)*(1-p)+b:
            raise ArithmeticError("error recurrence failed")
    return new, c, b


def success_bounds(tau, slates=60, required=8, cells=640):
    """Enclose the joint probability. Round only after the single-cell binomial."""
    if not (0 <= tau <= 1 and 1 <= required <= slates and cells > 0):
        raise ValueError("invalid probability or event")
    hit, den = tau.as_integer_ratio()
    low = sum(comb(slates, k)*hit**k*(den-hit)**(slates-k) for k in range(required))
    total = den**slates
    scale = 10**22
    left, remain = divmod((total-low)*scale, total)
    return tuple(F(x**cells, scale**cells) for x in (left, left+bool(remain)))


def bracket(n, v, scale=10**8):
    def side(i):
        lo, hi = success_bounds(exposure(0, F(i, scale), n, v)[0])
        if lo > TARGET:
            return 1
        if hi < TARGET:
            return -1
        raise ArithmeticError("unresolved success probability")

    l, r = 0, scale
    if side(l) != -1 or side(r) != 1:
        raise ValueError("threshold outside the open unit interval")
    while r-l > 1:
        mid = (l+r)//2
        if side(mid) == 1:
            r = mid
        else:
            l = mid
    return F(l, scale), F(r, scale)


def max_exploration(target, v=ROBUST):
    """Largest eta attaining a limiting accuracy at least target, given p0>0."""
    if not UNIFORM < target < 1 or v.f >= v.a or v.c != 0 or v.d != 0:
        raise ValueError("need an informative binary channel and an interior target above chance")
    num = (v.a-v.f)*target*(1-target)
    den = (target-UNIFORM)*(v.a*(1-target)+v.f*target)
    return min(1, num/den)


def fixed_point(v, eta=F(1, 2), scale=10**10):
    if not 0 < eta <= 1 or v.f == 0:
        raise ValueError("interior root requires exploration and false admissions")
    lo, hi = 0, scale
    while hi-lo > 1:
        mid = (lo+hi)//2
        p = F(mid, scale)
        if projection(p, eta, 8, v)[0] > p:
            lo = mid
        else:
            hi = mid
    return F(lo, scale), F(hi, scale)


def case(v):
    z = {}
    for n in (7, 8, 9, 10):
        tau = exposure(0, F(1, 2), n, v)[0]
        lo, hi = success_bounds(tau)
        if not (hi < TARGET if n == 7 else lo > TARGET):
            raise ArithmeticError("width classification failed")
        z[n] = {"hit": float(tau), "joint": float((hi+lo)/2),
                "eta_min": list(map(float, bracket(n, v)))}
    limit = max_exploration(F(999, 1000), v)
    if not bracket(10, v)[1] < limit < bracket(9, v)[0]:
        raise ArithmeticError("first jointly feasible width changed")
    lo, hi = fixed_point(v)
    if projection(lo, F(1, 2), 8, v)[0] <= lo or projection(hi, F(1, 2), 8, v)[0] >= hi:
        raise ArithmeticError("invalid fixed point bracket")
    return {"a": str(v.a), "f": str(v.f), "widths": z, "eta_max_999": str(limit),
            "half_equilibrium": list(map(float, (lo, hi)))}


if __name__ == "__main__":
    print(json.dumps({"registered": case(ROBUST), "rate_box": case(WORST)}, indent=2))
