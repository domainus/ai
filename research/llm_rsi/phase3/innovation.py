"""Two-column forecast and full-space test for blind curriculum selection."""
import json
import sys
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import network, twins as t
from .domain import HERE, seed

REDUCED, FULL = 8511, 8512
N, D, K, M = 4096, t.D, t.K, t.M
CAPS = (16, 64)
DOSES = (0., 1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 3/4, 1.)
FORECAST = HERE / f"innovation-{REDUCED}.json"
OUT = HERE / f"innovation-{FULL}.json"


def frame(rng):
    # One known plane, one row of a skew orthogonal map on the rest.
    q, _ = np.linalg.qr(rng.standard_normal((D+2, D+2)))
    return q.T.astype(np.float32)


def intercept(a):
    if not 0 <= a <= 1:
        raise ValueError("dose")
    return np.sqrt(1-a*t.SINE**2), t.SINE*np.sqrt(a)


def space(rng, a, size, axes):
    z = rng.standard_normal((size, K*M, D+2), dtype=np.float32)
    e, _, n, h = axes[:4]
    base = np.sqrt(1-a)*e + np.sqrt(a)*t.frame.RHO*n
    goal = base + np.sqrt(a)*t.SINE*h
    return z, (z @ base).reshape(size, K, M), (z @ goal).reshape(size, K, M)


def residual(z, path, axes):
    # Only the known plane and novel input n enter the projection.
    erase = axes[:3]
    chosen = z[np.arange(len(z))[:, None], M*np.arange(K)+path.clip(min=0)]
    row = chosen.sum(1) - K*z.mean(1)
    row -= (row @ erase.T) @ erase
    return t.direction(row)*(path[:, :1] >= 0)


def reduce(rng, b, path):
    i = path.clip(min=0)
    d = (np.take_along_axis(b, i[..., None], -1)[..., 0] - b.mean(-1)).sum(-1)
    noise = rng.chisquare(D-2, size=len(b))*K*(1-1/M)
    return d/np.sqrt(d*d+noise)*(path[:, 0] >= 0)


def batch(rng, a, count, axes):
    if axes is None:
        scores, z = rng.standard_normal((2, count, K, M), dtype=np.float32)
        c, q = intercept(a)
        target = c*scores + q*z
    else:
        z, scores, target = space(rng, a, 2*count, axes)
    preferred = target.argmax(-1)
    board = network.draw(rng, preferred, M, t.P)
    order = np.argsort(-scores, axis=-1, kind="stable")[:, None]
    path, cost = network.solve(board, order, np.zeros(order.shape[:-1], np.int32), max(CAPS))
    path, cost = path[:, 0], cost[:, 0]
    if axes is None:
        cosine = reduce(rng, z, path)
    else:
        v = residual(z, path, axes)
        cosine = v @ axes[3]
    rows = []
    for cap in CAPS:
        hit = (path[:, 0] >= 0) & (cost <= cap)
        intended = (preferred == path).all(1) & hit
        dot = 0.
        if axes is not None:
            pair = (v*hit[:, None]).reshape(count, 2, -1)
            dot = np.sum(pair[:, 0]*pair[:, 1], dtype=np.float64)/count
        rows.append([hit.mean(), intended.mean(), np.mean(hit*cosine, dtype=np.float64),
                     dot, np.minimum(cost, cap).mean()])
    return np.array(rows)


def table(key, count=N, block=128):
    if key not in (REDUCED, FULL) or count % block:
        raise ValueError("stage or batch size")
    rng = np.random.default_rng(seed("curriculum", key))
    axes = frame(rng) if key == FULL else None
    rows = {}
    for a in DOSES:
        means = np.mean([batch(rng, a, block, axes) for _ in range(count//block)], 0)
        for cap, (hit, intended, mu, dot, cost) in zip(CAPS, means, strict=True):
            entry = dict(a=a, hit=hit, intended=intended, mean=mu, cost=cost,
                         info=mu**2/hit if hit else 0.)
            if axes is not None:
                entry.update(dot=dot, blind=dot/hit if hit else 0.)
            rows.setdefault(str(cap), []).append(entry)
    return rows


def best(row, name):
    return max(range(len(row)), key=lambda i: row[i][name])


def check(forecast, rows):
    checks = {}
    for cap, r in rows.items():
        p = forecast[cap]
        if not all([x["a"] for x in s] == list(DOSES) for s in (p, r)):
            raise ValueError("dose mismatch")
        b, j, f = best(r, "blind"), best(r, "info"), best(p, "info")
        errors = np.max([[abs(x["hit"]-y["hit"]), abs(x["mean"]-y["mean"]),
                          abs(x["mean"]**2-y["dot"])] for x, y in zip(p, r, strict=True)], 0)
        floor = .90*r[j]["info"]
        win = (max(errors) < .04 and 0 < r[b]["a"] < 1 and
               min(r[b]["info"], r[f]["info"]) >= floor and
               r[b]["info"] >= r[-1]["info"]+.02)
        checks[cap] = dict(errors=errors.tolist(), blind=r[b]["a"], best=r[j]["a"],
                           forecast=r[f]["a"], passed=bool(win))
    return checks


def run(key):
    output = FORECAST if key == REDUCED else OUT
    if output.exists():
        raise FileExistsError(output)
    if key == FULL:
        data = FORECAST.read_bytes()
        forecast = json.loads(data)
        if (forecast["key"], forecast["count"]) != (REDUCED, N):
            raise ValueError("forecast")
    start = perf_counter()
    rows = table(key)
    record = dict(key=key, count=N, rows=rows, seconds=perf_counter()-start)
    if key == FULL:
        record.update(sha256=sha256(data).hexdigest(), checks=check(forecast["rows"], rows))
    with output.open("x") as dst:
        print(json.dumps(record, allow_nan=False, indent=2), file=dst)
    print(record.get("checks"), record["seconds"])


if __name__ == "__main__":
    run(int(sys.argv[1]))
