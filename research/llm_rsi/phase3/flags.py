"""What adaptive sign and dose choice can buy using hit flags alone."""
from functools import cache
import json
from math import comb
from time import perf_counter

import numpy as np

from . import mirror as m
from .domain import HERE, seed

KEY, COUNT = 8522, 512
OUT = HERE/f"flags-{KEY}.json"
MODES = ("same", "balanced", "switch")


def envelope(p, h, length):
    """Drop the shared-error term. Keep exact successful-count states."""
    active = [(float(x), float(y)) for x, y in zip(p, h, strict=True) if x*y > 0]
    p, h = zip(*active, strict=True) if active else ((), ())

    @cache
    def value(left, counts):
        if not left:
            x = sum(c*b for c, b in zip(counts, h, strict=True))
            return x/(1+x)
        miss = value(left-1, counts)
        best = miss
        for j, chance in enumerate(p):
            more = counts[:j]+(counts[j]+1,)+counts[j+1:]
            best = max(best, miss+chance*(value(left-1, more)-miss))
        return best

    return value(length, (0,)*len(p))


def binomial(n, p):
    return np.array([comb(n, k)*p**k*(1-p)**(n-k) for k in range(n+1)])


def weights(a, b, k, d):
    v = 1-a*a-b*b
    if v <= 0:
        raise ValueError("singular residual")
    c = a*b*d/(v+b*b*k)
    j = a*(a*k-b*c*d)/v
    return (a-b*c)/(v*(1+j)), (a+b*c)/(v*(1+j)), j/(1+j)


def forecast():
    cells = json.loads(m.i.FORECAST.read_bytes())["rows"]["64"][-4:]
    each, chances, info = [], [], []
    k = np.arange(m.L+1)
    i, j = np.indices((m.L//2+1,)*2)
    for dose, cell in zip(m.DOSES, cells, strict=True):
        p = cell["hit"]
        q = cell["mean"]/p
        r = dose/cell["a"]
        a, b = q*np.sqrt(r), q*np.sqrt(1-r)
        full, half = binomial(m.L, p), binomial(m.L//2, p)
        each.append([full@weights(a, b, k, k)[2], half@weights(a, b, i+j, i-j)[2]@half,
                     full@weights(a, b, k, k%2)[2]])
        chances.append(p)
        info.append(a*a/(1-q*q))
    return each, envelope(chances, info, m.L)


def collect(records, mode):
    """Read one bank per turn. Accumulate flags before setting terminal weights."""
    count, _, length, d = records.shape
    if mode not in MODES:
        raise ValueError("policy")
    hist = np.zeros((count, 2), int)
    sums = np.zeros((count, 2, d))
    idx = np.arange(count)
    for j in range(length):
        if mode == "switch":
            sign = hist.sum(1) % 2
        else:
            sign = int(mode == "balanced" and j >= length//2)
        z = records[idx, sign, j]
        hist[idx, sign] += np.any(z != 0, axis=-1)
        sums[idx, sign] += z
    return hist, sums


def evaluate(records, h, fit):
    p, w, c = fit["p"], fit["within"], fit["cross"]
    a, b = np.sqrt(np.maximum(0., [w+c, w-c])/2)/p
    result = {}

    def score(name, pred, hist):
        gain = 1-np.square(pred-h).sum(1)
        result[name] = dict(reduction=gain.mean(), hits=hist.sum(0).tolist(),
                            samples=gain.tolist())

    for name in MODES:
        counts, sums = collect(records, name)
        k, l = counts.T
        pos, neg, _ = weights(a, b, k+l, k-l)
        score(name, pos[:, None]*sums[:, 0]+neg[:, None]*sums[:, 1], counts)
        if name == "balanced":
            score("fixed", fit["weight"]*sums.sum(1), counts)
    return result


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    prior, bound = forecast()
    fit = json.loads(m.OUT.read_bytes())["fits"][1]["new"]
    rng = np.random.default_rng(seed("counts", KEY))
    z, h, cost, _ = zip(*(m.draw(rng, 1/3) for _ in range(COUNT)), strict=True)
    scores = evaluate(np.stack(z), np.stack(h), fit)
    gains = np.array([scores[x]["reduction"] for x in (*MODES, "fixed")])
    errors = abs(gains[:3]-prior[1])
    passed = max(errors) < .05 and gains[2] >= max(gains[0]+.08, gains[3]+.02)
    summary = dict(key=KEY, forecast=prior, bound=bound, results=scores,
                   both_banks_cost=sum(cost), errors=errors.tolist(), passed=bool(passed),
                   seconds=perf_counter()-start)
    with OUT.open("x") as dst:
        print(json.dumps(summary, allow_nan=False, separators=(",", ":")), file=dst)
    print(gains, bound, passed, summary["seconds"])


if __name__ == "__main__":
    main()
