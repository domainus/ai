"""Exact finite-horizon comparisons supplied as a stress case for myopic optimality."""

from fractions import Fraction as Q
from functools import cache
import json

H = Q(31, 32), Q(3, 4)
L = Q(1, 32), Q(1, 40)
CHANNELS = {2: (H, L), 8: ((Q(1), Q(5, 8)), (Q(199, 1000), Q(1, 8)))}


def step(p, switch, n=2):
    t = f = Q()
    high, low = CHANNELS[n]
    for head, tail in ((high, low), (low, high)):
        if not switch:
            tail = head
        miss = Q(1)
        for j in range(n):
            a, b = head if not j % 2 else tail
            t += miss*p*a/2
            f += miss*(1-p)*b/2
            miss *= 1-p*a-(1-p)*b
    return t, f


def mean(switch, n=2):
    if n not in (2, 8):
        raise ValueError("unregistered example")
    @cache
    def value(t, p):
        if t == (9 if n == 2 else 7):
            return p
        yes, no = step(p, switch, n)
        return (yes*value(t+1, (t*p+25)/(t+25)) + no*value(t+1, t*p/(t+25))
                + (1-yes-no)*value(t+1, p))

    return value(1, Q(3, 5) if n == 2 else Q(1, 2))


def reversal():
    for (a, f), (b, h) in CHANNELS.values():
        if not (a > b and f > h and a-f > b-h and a*h > b*f):
            raise ArithmeticError("one-step optimality lost")
    x, y = mean(True), mean(False)
    if not Q(351, 10**6) < y-x < Q(352, 10**6):
        raise ArithmeticError("no strict reversal")
    short = mean(False, 8)-mean(True, 8)
    if not Q(246, 10**6) < short < Q(247, 10**6):
        raise ArithmeticError("no six-update reversal")
    return {"alternate": str(x), "shared": str(y), "difference": str(y-x),
            "six_visit_difference": str(short)}


if __name__ == "__main__":
    print(json.dumps(reversal(), sort_keys=True, indent=2))
