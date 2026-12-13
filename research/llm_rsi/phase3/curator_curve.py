"""Public measurement curve for training an optimizer on verified solutions."""

import json
from math import sqrt
from time import perf_counter

import numpy as np

from . import network
from .domain import HERE, seed

KEY = 8801
COUNT = 1024
LEVELS = (.25, .36, .49, .5625, .64, .7225, .81, .9025, 1.)
OUT = HERE / f"curator-curve-{KEY}.json"


def sweep(key, n, sites, width, caps, levels=LEVELS):
    """Resolve both option features and site observations along v, then perpendicular."""
    rng = np.random.default_rng(seed("curator-curve", key, sites, width))
    signal, noise = rng.normal(size=(2, n, sites, width))
    winner = signal.argmax(2)
    masks = network.draw(rng, winner, width, .91*width**(-2/(sites-1)))
    rows = []
    for align in levels:
        c = sqrt(1-align**2)
        view = align*signal + c*noise
        order = np.argsort(-view, axis=-1, kind="stable")[:, None]
        for cap in caps:
            path, used = network.solve(masks, order, np.zeros((n, 1, sites), np.int32), cap)
            keep = path[:, 0, 0] >= 0
            if not keep.any():
                rows.append(dict(align=align, cap=cap, count=0, preferred=0,
                                 work=int(used.sum())))
                continue

            def moment(field):
                vals = np.take_along_axis(field[keep], path[keep, 0, :, None], axis=2)
                return (vals[..., 0]-field[keep].mean(-1)).sum(1)/sqrt(sites*(1-1/width))

            v, easy = moment(signal), moment(view)
            along = moment(c*signal-align*noise)
            rows.append(dict(align=align, cap=cap, count=int(keep.sum()),
                             preferred=int((path[:, 0]==winner).all(1).sum()), work=int(used.sum()),
                             target=float(v.mean()), ranking=float(easy.mean()),
                             transverse=float(along.mean()), sd=float(along.std())))
    return np.array([[r.get(k, 0.) for k in METRICS] for r in rows])


METRICS = ("align", "cap", "count", "preferred", "work", "target", "ranking", "transverse", "sd")


def table(sites, width, caps, batch=16):
    if COUNT % batch:
        raise ValueError("batch split")
    all_rows = np.stack([sweep((KEY, i), batch, sites, width, caps)
                         for i in range(COUNT//batch)])
    rows = []
    for block in all_rows.transpose(1, 0, 2):
        n = block[:, 2]
        row = block[0].copy()
        row[2:5] = block[:, 2:5].sum(0)
        if n.sum():
            row[5:8] = n@block[:, 5:8]/n.sum()
            row[8] = sqrt(n@(block[:, 8]**2+(block[:, 7]-row[7])**2)/n.sum())
        rows.append(dict(zip(METRICS, row.tolist(), strict=True)))
    return dict(sites=sites, width=width, rows=rows)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    clock = perf_counter()
    rows = [table(16, m, [64, 256]) for m in (12, 16, 24, 32)]
    rows += [table(20, m, [64]) for m in (12, 16, 20, 24, 32, 48, 64)]
    with OUT.open("x") as dest:
        print(json.dumps(dict(key=KEY, count=COUNT, rows=rows, seconds=perf_counter()-clock),
                         allow_nan=False, separators=(",", ":")), file=dest)


if __name__ == "__main__":
    main()
