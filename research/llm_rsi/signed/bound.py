"""Integer upper bound on a simultaneous six-visit score-margin event."""

from fractions import Fraction as Q
import json

import numpy as np

SCALE = 1 << 46
MESH = 4
COINS = 1 << 16
BARRIERS = {176: (3, 19, 44, 78, 121, 181), 184: (4, 21, 48, 84, 132, 199)}
R = Q(64, 65)


def rate_floor(gap, floor):
    """The other six scores lie at least floor below truth at batch start."""
    if not 0 <= floor <= gap:
        raise ValueError("invalid gap interval")
    top = 65**gap+64**gap
    return (COINS*top)//(top+6*64**floor*65**(gap-floor))


def step(values, rates):
    up, stay, down = values[:, 2:], values[:, 1:-1], values[:, :-2]
    # The adversary can choose a favorable sign probability anywhere in [7/8, 1].
    move = np.maximum(up, (7*up+down+7)//8)
    mix = (rates*move+(COINS-rates)*stay+COINS-1)//COINS
    return np.maximum(move, mix)


def failure(batch, bounds, mesh=MESH):
    """Upper bound in units of 2^-46 for one rival being a first violator."""
    if not (type(batch) is int and 1 <= batch <= 184 and 1 <= len(bounds) <= 6 and
            all(type(d) is int and d >= 0 for d in bounds) and type(mesh) is int and 1 <= mesh <= 32):
        raise ValueError("invalid certificate dimensions")
    n = len(bounds)
    radius = n*batch
    value = SCALE*(np.arange(-radius, radius+1, dtype=np.int64) < bounds[-1]).astype(np.int64)
    for t in reversed(range(n)):
        lo = bounds[t-1] if t else 0
        hi = t*batch
        if lo > hi:
            return SCALE
        starts = np.arange(lo, hi+1, mesh, dtype=np.int64)
        # One rate floor for the entire pre-batch gap bin, held for every query.
        rates = np.array([rate_floor(min(hi, int(s)+mesh-1), lo) for s in starts], np.int64)[:, None]
        index = (starts+radius)[:, None]+np.arange(-batch, batch+mesh)
        strip = np.take(value, index, mode="clip")
        for _ in range(batch):
            strip = step(strip, rates)
        value = np.full_like(value, SCALE)
        # Any padded positions of the last strip are discarded.
        value[lo+radius:hi+radius+1] = strip.ravel()[:hi-lo+1]
        # Preserve a decreasing majorant on reachable states, even at bin edges.
        reachable = value[:hi+radius+1]
        reachable[:] = np.maximum.accumulate(reachable[::-1])[::-1]
    result = int(value[radius])
    if not 0 <= result <= SCALE:
        raise ArithmeticError("probability overflow")
    return result


def certificate():
    cells, total = {}, 0
    for b, bounds in BARRIERS.items():
        risk = failure(b, bounds)
        total += 320*7*risk
        floor = 1/(1+7*R**bounds[-1])
        if floor < Q(7027 if b == 176 else 7575, 10000):
            raise ArithmeticError("mass threshold")
        cells[str(b)] = {"margins": list(bounds), "risk_units": risk, "mass_lower": str(floor)}
    if 200*total >= SCALE:
        raise ArithmeticError("unproven joint probability")
    return dict(scale=SCALE, rate_units=COINS, mesh=MESH, cells=cells, union_upper_units=total,
                union_upper=str(Q(total, SCALE)))


if __name__ == "__main__":
    print(json.dumps(certificate(), indent=2, sort_keys=True))
