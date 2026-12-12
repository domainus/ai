"""Integer upper bound on false matching's blind 64-draw success prior to the trial."""

from fractions import Fraction as Q
from functools import cache
from itertools import accumulate
from math import comb, factorial

SCALE = 1 << 144
CAP = 128


def below(slots, multiplier, *, steps=6, limit=CAP):
    """Floor each mass on 0..limit. Higher counts can never move back into this interval."""
    mass = [SCALE]+[0]*limit
    for g in range(1, steps+1):
        p = Q(multiplier*(64*g*g-1), 128*g*g*30*g)
        a, d = p.numerator, p.denominator
        for _ in range(slots):
            mass = [((d-a)*u+a*v)//d for u, v in zip(mass, [0]+mass[:-1], strict=True)]
    return list(accumulate(mass))


@cache
def risk(slots):
    truth = below(slots, 3)
    rival = below(slots, 1)
    # Omitted mass above r can never affect its CDF. At most r+1 new units per trial.
    value, r = min((a+6*slots*(r+1)+64*(SCALE-b), r)
                   for r, (a, b) in enumerate(zip(truth, rival, strict=True)))
    assert value > 0 and 0 < r < CAP
    return value, r


def certificate():
    rows = []
    total = count = 0
    for m in range(1, 8):
        for long in range(max(0, m-3), min(4, m)+1):
            slots = long*216+(m-long)*192
            paths = comb(4, long)*comb(3, m-long)*factorial(m)
            bound, threshold = risk(slots)
            rows.append(dict(length=m+1, slots=slots, cycles=paths, threshold=threshold,
                             upper_units=str(bound)))
            total += paths*bound
            count += paths
    assert count == sum(factorial(7)//factorial(7-m) for m in range(1, 8))
    extra = Q(64*(7*(1 << 18)+8), 8*(1 << 28)*36)
    upper = (1+Q(total, SCALE))/8+extra
    assert upper < Q(37631, 100000)
    return {"count": count, "scale": str(SCALE), "cycles": rows,
            "rounding": str(extra), "upper": str(upper), "upper_ceil_1e12": -(-upper*10**12//1)}
