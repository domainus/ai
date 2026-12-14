"""9340. Public headroom and certificate audit before learning."""

from hashlib import sha256
import json
from math import comb
from time import perf_counter

import numpy as np

from . import pallet as p, pallet_search as ps
from .domain import HERE, seed

KEY = 9340
TRIES = 16
PANEL = 96
ARMS = ("random", "clear", "order", "look", "space", "air", "wind", "room", "pairs", "full")


def rates(hits):
    hist = np.bincount(hits.sum(-1), minlength=TRIES+1)
    values = [sum(int(t)*(comb(TRIES, k)-comb(TRIES-i, k)) for i, t in enumerate(hist))
              / (len(hits)*comb(TRIES, k)) for k in (1, 4, 16)]
    return dict(rates=values, hist=hist.tolist())


def panel(n):
    t0 = perf_counter()
    jobs, recipes, draws = zip(*(p.bridge(seed("bridge", KEY, n, i), n, 4*n, 4, count=True)
                                 for i in range(PANEL)))
    for job, order in zip(jobs, recipes):
        job.prefix(order)
        if not all(ps.inspect(job)[1:6]):
            raise ArithmeticError("rejected generator solution")
    report = dict(draws=sum(draws), moving=sum(len(set(q)) for q in recipes),
                  jobs=sha256(np.stack([m.words() for m in jobs]).tobytes()).hexdigest(),
                  prep=perf_counter()-t0)
    checked = [set() for _ in jobs]
    for name in ARMS:
        t0 = perf_counter()
        stats, words = ps.search(jobs, seed("run", KEY, n), name, TRIES, 4*n)
        wall = perf_counter()-t0
        found = stats[..., 0] == 1
        if (stats[..., 0] == 0).any():
            raise ArithmeticError("false refutation")
        new = 0
        for i, j in zip(*np.where(found)):
            answer = words[i, j, :4*n].tobytes()
            if answer not in checked[i]:
                jobs[i].prefix(answer)
                checked[i].add(answer)
                new += 1
        report[name] = dict(**rates(found), seconds=wall, new_replays=new,
                            nodes=int(stats[..., 1].sum()), choices=int(stats[..., 2].sum()),
                            hit_bits=np.packbits(found).tobytes().hex(),
                            sha256=sha256(words[found].tobytes()).hexdigest())
        print(n, name, *(round(x, 3) for x in report[name]["rates"]), round(wall, 3))
    return report


if __name__ == "__main__":
    ps.native()
    start = perf_counter()
    ladder = {n: panel(n) for n in (8, 10, 12, 14, 16)}
    record = dict(key=KEY, panel=PANEL, tries=TRIES, seconds=perf_counter()-start,
                  ladder=ladder, chambers=ps.inspect(p.chambers()))
    record["sources"] = {x: sha256((HERE/x).read_bytes()).hexdigest() for x in
                         ("domain.py", "pallet.py", "pallet.cpp", "pallet_search.py", "pallet_check.py")}
    with (HERE/f"pallet-{KEY}.json").open("x") as f:
        print(json.dumps(record, indent=2), file=f)
