"""Post-hoc control. Keep implications of the selected probe alone on public 6601."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import harvest as h, teaching as t
from .domain import HERE, seed
from .offspring import start
from .pilot import digest, measure


def single(args):
    return h.trial(args, ("winner",))["winner"]


def run():
    tic = perf_counter()
    original = (HERE/"harvest-6601.json").read_bytes()
    old = json.loads(original)
    source = start(["HARVEST.md"])
    menu = h.fixed()
    assert digest(menu) == digest(old["menu"])
    root = seed("implication", old["seed"])
    with ProcessPoolExecutor(10) as pool:
        graphs = t.panel(root, t.WORLDS, True, pool)
        assert digest(graphs) == old["graphs"]
        inputs = [(x, seed(root, i), menu) for i, x in enumerate(graphs)]
        rows = list(pool.map(single, inputs))
    x = np.array([r["costs"] for r in rows])
    result = {}
    for cap in (h.PRIMARY, h.STOP):
        good = x <= cap
        numbers = dict(passes=measure(good.sum(axis=1), t.RUNGS), hits=int(good.sum()))
        for name in ("branch", "agree"):
            other = np.array([r[name]["costs"] for r in old["data"]]) <= cap
            numbers[name] = dict(gained=int((other & ~good).sum()), lost=int((good & ~other).sum()))
        result[cap] = numbers
        print(cap, numbers)
    print("Checked", sum(r["checked"] for r in rows))
    record = dict(seed=old["seed"], public=sha256(original).hexdigest(), source=source,
                  graphs=digest(graphs), rows=rows, result=result, elapsed=perf_counter()-tic)
    with (HERE/"winner-6601.json").open("x") as f:
        json.dump(record, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    run()
