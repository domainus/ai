"""Direct deterministic first-passage forecasts on the two-type critical process."""

from collections import defaultdict
from fractions import Fraction as Q
import json

HORIZONS = (64, 256, 1024)
UNITS = 1 << 70


def ratio(gap):
    a = 1 << max(gap, 0)
    return a, a+(1 << max(-gap, 0))


def forecast(horizons=HORIZONS):
    if not horizons or any(type(t) is not int or not 1 <= t <= 1024 for t in horizons):
        raise ValueError("unsupported horizon")
    # Keep lower masses for paths that have or have not lost a previous strict lead.
    law = {(0, False): UNITS}
    count_true = count_other = 0
    cells = {}
    for t in range(1, max(horizons)+1):
        next_law = defaultdict(int)
        for (gap, lost), weight in law.items():
            p, q = ratio(gap)
            count_true += weight*p//q
            count_other += weight*(q-p)//q
            # A lead is lost exactly on a down step from +1 to 0.
            next_law[gap+1, lost] += weight*(3*q-p)//(4*q)
            next_law[gap-1, lost or gap == 1] += weight*(q+p)//(4*q)
        law = next_law
        if t in horizons:
            mass = sum(law.values())
            if mass > UNITS:
                raise ArithmeticError("invalid subprobability")
            def event(predicate):
                good = sum(w for key, w in law.items() if predicate(*key))
                return [good, UNITS-mass+good]
            cells[str(t)] = {"positive": event(lambda d, r: d > 0),
                             "lost": event(lambda d, r: r),
                             "other": [count_other//t, UNITS-count_true//t]}
    return cells


def certificate():
    cells = forecast()
    for metric in ("positive", "lost"):
        if not all(cells[str(a)][metric][1] < cells[str(b)][metric][0]
                   for a, b in zip(HORIZONS, HORIZONS[1:])):
            raise ArithmeticError("direction falsified")
    width = max(h-l for c in cells.values() for l, h in c.values())
    if not 0 <= Q(width, UNITS) < Q(1, 10**6):
        raise ArithmeticError("imprecise certificate")
    return {"cells": cells, "units": UNITS, "max_width": str(Q(width, UNITS))}


if __name__ == "__main__":
    print(json.dumps(certificate(), indent=2, sort_keys=True))
