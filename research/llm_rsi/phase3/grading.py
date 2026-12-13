"""Summarize the paired experiment by mean loss, with exact rechecks of the query laws."""
from fractions import Fraction as F
import json

from .domain import HERE
from .exposure import performance


def reversal(n=192):
    """One loss-only row with five losses out of eight, plus n−1 uninformative incomparable rows."""
    target = F(-5, n*8)
    active = performance((0, 2*n, (10, 16*n-10, 0)), n, target, n)
    radius = performance((-1, 2*n-1, (5, 16*(n-1), 3)), n, target, n)
    if not (radius[0] < active[0] and active[1] == 0 < radius[1]):
        raise ValueError("reversal")
    return float(radius[1])


def mean(values):
    return sum(values, F(0))/len(values)


def stats(record):
    paired = list(zip(record["probe"]["rows"], record["transfer"]["rows"], strict=True))
    old = json.loads((HERE/"coincidence-6201.json").read_bytes())["strong"][12:]
    for (p, t), u in zip(paired, old, strict=True):
        if len({(z["g"], z["offer"]) for z in (p, t, u)}) != 1:
            raise ValueError("identity")
    better = [F(p["target"]) for (p, t), u in zip(paired, old, strict=True) if u["delta"] > 0]
    print("formerly better", len(better), "visible", sum(u != 0 for u in better),
          "improved on probe", sum(u > 0 for u in better))
    transfer = [F(t["target"]) for _, t in paired]
    probe = [F(p["target"]) for p, _ in paired]
    print("keep parent, full-probe regret (bp)", float(10000*mean([max(x, 0) for x in transfer])),
          float(10000*mean([max(x, 0)-(x if y > 0 else 0)
                            for x, y in zip(transfer, probe, strict=True)])))
    print("max fresh delta", float(max(transfer)))
    for n in record["budgets"]:
        for rule in ("uniform", "active", "range"):
            mse, regret, choose, shifted, direct = [], [], [], [], []
            for p, t in paired:
                x, y = F(p["target"]), F(t["target"])
                v, a = performance(tuple_stats(p, rule), 2304, x, n)
                _, b = performance(tuple_stats(t, rule), 2304, y, n)
                mse.append(v)
                if x:
                    choose.append(a if x > 0 else 1-a)
                regret.append(max(x, 0)-x*a)
                shifted.append(max(y, 0)-y*a)
                direct.append(max(y, 0)-y*b)
            print(n, rule, len(choose), *[round(float(mean(series)*scale), 6)
                  for series, scale in [(mse, 10000), (choose, 100), (regret, 10000),
                                        (shifted, 10000), (direct, 10000)]])


def tuple_stats(row, rule):
    c, w, mass = row["table"][rule]["stats"]
    return c, w, tuple(mass)


if __name__ == "__main__":
    print("reversal", reversal())
    stats(json.loads((HERE/"active-6202.json").read_bytes()))
