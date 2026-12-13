"""A new Qwen solver workbench. Each bit selects one paired block of code."""

from random import Random
import json
from time import perf_counter

import numpy as np

from . import autosearch as a, experience as e
from .recount_experience import decode


def endpoints(key, trace, depth):
    """One parent and a mosaic of all six Qwen programs, before any test."""
    donors = decode(trace)
    rng = Random(e.seed("mosaic", key))
    order = rng.sample(range(e.N), e.N)
    parent = e.parents(donors, key)[depth % 3]
    donor = tuple(donors[order[j % e.N]][j] for j in range(len(parent)))
    return parent, donor


def programs(pair):
    return [a.combine(*pair, i) for i in range(a.COUNT)]


def merit(raw):
    """Hit count then total residual. One less hit cannot be rescued by any residual."""
    x = np.asarray(raw)
    return (x == 0).sum(-1)*1_000_000 - x.sum(-1)


def screen():
    start = perf_counter()
    r = json.loads((e.HERE/"transfer-5701.json").read_bytes())
    panels = []
    with e.ThreadPoolExecutor(6) as pool:
        bench = e.Bench(e.Builder(), pool)
        for i, row in enumerate(r["practice"]["offers"][:12]):
            key = e.seed("surface", i)
            cube = programs(endpoints(key, row, i))
            panel = e.panel(key, "surface", 3)
            data = bench.run(cube, panel, 1, "surface")
            errors = np.array([data[p][:, 0] for p in cube])
            panels.append(errors)
    result = dict(sha=e.digest(r["practice"]["offers"][:12]), errors=np.array(panels).tolist(),
                  cost=bench.cost, seconds=perf_counter()-start)
    with (e.HERE/"surface.json").open("x") as f:
        print(json.dumps(result, sort_keys=True, separators=(",", ":")), file=f)


def describe():
    raw = json.loads((e.HERE/"surface.json").read_bytes())
    b = np.array(raw["errors"])
    hits = (b == 0).sum(-1)
    print("seconds", raw["seconds"], "cost",sum(row["runs"]*row["starts"] for row in raw["cost"]))
    print("unique", [row["runs"] for row in raw["cost"]])
    print("start",hits[:, 0], "ceiling",hits.max(1), "mean", hits.mean(1).round(1))
    for n in [6, 18]:
        for rule in [a.FLAT, a.MIXED]+[(op,)*a.BITS for op in a.OPS[1:]]:
            picks = [[a.search(rule, a.orders((k, j)), x.__getitem__)["best"]
                      for j, x in enumerate(merit(b[..., :n]))] for k in range(32)]
            test = b[..., -12:] if n == 6 else b
            print(n, "mixed" if rule == a.MIXED else rule[0],
                  round(float((test[np.arange(len(b)), picks] == 0).mean()), 4))


if __name__ == "__main__":
    screen()
    describe()
