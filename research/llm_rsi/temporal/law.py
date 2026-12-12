"""Exact finite checks for the forced walk, paired order and adverse schedules."""

from fractions import Fraction as Q
from itertools import product
import json


EARLY = (7, 7, 4, 0, 0, 0)
LATE = EARLY[::-1]
STEADY = (3,)*6
ORDERS = {"early": EARLY, "late": LATE, "steady": STEADY,
          "full": (7,)*6, "unshifted": (0,)*6}


def lead(passes):
    gap = 0
    for yes in passes:
        gap += 1 if yes else -1
        if gap > 0:
            return True
    return False


def joint():
    mass = [0]*4
    for bits in product((0, 1), repeat=6):
        num = 1
        for yes, level in zip(bits, EARLY, strict=True):
            points = 25-3*level
            num *= points if yes else 32-points
        mass[2*lead(bits)+lead(reversed(bits))] += num
    den = 32**6
    if sum(mass) != den or min(mass) <= 0 or (mass[1]-mass[2])*20 <= 7*den:
        raise ArithmeticError("order prediction")
    return dict(numerators=mass, denominator=den, difference=str(Q(mass[1]-mass[2], den)))


def block(order, k):
    """Probability of visiting a nonpositive forced score in [2^k, 2^(k+1))."""
    if not order or not all(type(x) is int and 0 <= x <= 7 for x in order) or not 0 <= k <= 10:
        raise ValueError("unsupported check")
    n = 1 << k
    prob = [1]
    for t in range(1, 2*n):
        up = 25-3*order[(t-1) % len(order)]
        prob = [up*a+(32-up)*b for a, b in zip([0]+prob, prob+[0], strict=True)]
        if t >= n:
            prob[:t//2+1] = [0]*(t//2+1)
    return 1-Q(sum(prob), 32**(2*n-1))


def schedule_checks():
    a = Q(7, 8)
    for level in range(8):
        # Count every activation/shift/grade triple on a wrong type.
        points = [sum(25 if (x+shift*(u < level)) % 8 == 0 else 1
                      for u in range(7) for shift in range(8)) for x in range(8)]
        rates = [Q(k, 7*8*32) for k in points]
        if rates != [Q(25-3*level, 32)]+[Q(7+3*level, 224)]*7:
            raise ArithmeticError("bad grade marginal")
        f = rates[0]
        if not (Q(1, 8) <= f <= Q(25, 32) and a+f >= 1 and max(rates[1:]) <= Q(1, 8)):
            raise ArithmeticError("gap hypothesis")
    for order in (EARLY, LATE, STEADY):
        if sum(9-3*j for j in order) != 0:
            raise ArithmeticError("period drift")
    # For the adaptive visit-index counterexample use e^x <= 1/(1-x), e < 3.
    l, n = Q(1, 100), 2**160
    up = Q(3, 4)+2*(-Q(9, 16)+Q(21, 1600))+Q(200, n)
    if not (up < -Q(3, 10) and 1-l*Q(3, 16)+8*l*l/(1-4*l) < 1-Q(8, 10000)
            and 2501*3**50 < n and (Q(4999, 1000)/1000+1)**1000 > 100):
        raise ArithmeticError("adaptive example")
    return dict(drift_upper=str(up), stop_probability_upper=str(Q(2501*3**50, n)))


def certificate():
    return {"paired": joint(), "schedule": schedule_checks(),
            "dyadic_hit": {arm: [str(block(word, k)) for k in range(7)]
                           for arm, word in ORDERS.items()}}


if __name__ == "__main__":
    print(json.dumps(certificate(), sort_keys=True, indent=2))
