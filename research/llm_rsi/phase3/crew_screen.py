"""Development only. Can a reusable update recover a useful field from new witnesses?"""
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np

from . import catalogue as ca, crew
from .domain import HERE, seed
from .pilot import digest


def split(a, f):
    """Remove everything expressible as a sum of job terms."""
    coef = np.linalg.lstsq(a.astype(float), f, rcond=1e-9)[0]
    return f-a@coef


def signal(key, spec):
    """Four small calibration problems in the same public market."""
    recorded, actual, scans = [], [], 0
    for i in range(4):
        a, p = ca.supply(seed(key, i), 10, 4, 8, *spec)
        f = ca.features(a)
        z = split(a, f)
        out, meta = crew.attempt(a, [seed(key, i, 'start')], 4, 10)
        scans += int(meta[:, 2].sum())
        actual.append(np.stack([x[p].mean(0) for x in (f, z)]))
        if meta[0, 0]:
            recorded.append(np.stack([x[out[0]].mean(0) for x in (f, z)]))
    heard = np.mean(recorded, 0) if recorded else np.zeros_like(actual[0])
    return heard, np.mean(actual, 0), len(recorded), scans


def trials(key, spec, b, r, mult, g, planted):
    a, p = ca.supply(key, b, r, mult, *spec)
    f = ca.features(a)
    z = split(a, f)
    hand = f[:, 6]*1.5
    # Compare a modulated pair heuristic to the simplest linear estimators.
    rules = dict(Plain=(-1, None), BP=(4, None), Long=(12, None),
                 Co=(4, hand), Anti=(4, -hand),
                 Sign=(4, np.sign(g[0, 6])*hand), Local=(4, f@g[0]/3),
                 Residual=(4, z@g[1]/3), Debias=(4, f@g[1]/3),
                 Known=(4, np.sign(planted[0, 6])*hand),
                 Cheat=(4, np.sign(f[p, 6].mean())*hand))
    keys = [seed(key, 'tie', j) for j in range(4)]
    data = {}
    for name, (turns, field) in rules.items():
        _, meta = crew.attempt(a, keys, turns, b, field)
        data[name] = meta.sum(0).tolist()
    return digest(a.tolist()), data


def block(s):
    key, spec = s
    g, p, successes, scans = signal(seed(key, 'calibrate'), spec)
    vals = {}
    for b, r, m in [(24, 4, 8), (24, 5, 12), (32, 5, 14)]:
        u = seed(key, b, r, m)
        h, metrics = trials(u, spec, b, r, m, g, p)
        vals[f"{b}-{r}-{m}"] = [h, list(metrics.values())]
    return dict(params=list(spec), key=key, signed_signal=g[:, 6].tolist(),
                planted_signal=p[:, 6].tolist(), successes=successes, cal_scans=scans,
                metrics=vals, names=list(metrics))


def report(rows):
    slots = {}
    for k in rows[0]["metrics"]:
        totals = np.array([x["metrics"][k][1] for x in rows]).sum(0)
        slots[k] = dict(zip(rows[0]["names"], totals.tolist(), strict=True))
    return slots


def screen(key=7400):
    specs = [(f, 2, u, whole) for f in (.5, .9) for u in (0., .25, .5, .75, 1.)
             for whole in ([False, True] if 0 < u < 1 else [False])]
    crew.kernel()
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(block, [(seed(key, j, *s), s) for j in range(16) for s in specs]))
    return dict(key=key, elapsed=perf_counter()-start, totals=report(rows), cases=rows)


if __name__ == "__main__":
    data = screen()
    for k, stats in data["totals"].items():
        print(k, {n:v[0] for n,v in stats.items()})
    print(data["elapsed"])
    with (HERE/"crew-screen.json").open("x") as handle:
        print(json.dumps(data, sort_keys=True, separators=(",", ":")), file=handle)
