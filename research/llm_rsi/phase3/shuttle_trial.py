"""54B. Reuse a proof table across a public routing ladder."""
import json
from hashlib import sha256
from math import comb
from random import Random
from time import perf_counter

import numpy as np

from . import shuttle as m, shuttle_table as st
from .domain import HERE, seed

LEVELS = ((5, 35), (6, 54), (7, 73), (8, 96), (9, 122), (10, 150))
TRIALS = 16
SIZE = 64
KEY = 9363
MODES = {"cut": (0, 2), "single": (1, 2), "pairs": (2, 2), "stay": (3, 2),
         "match": (4, 2), "long": (0, 8), "extra": (3, 8)}


def rates(hist):
    return [sum(n * (1 - comb(TRIALS-i, k)/comb(TRIALS, k)) for i, n in enumerate(hist))
            / sum(hist) for k in (1, 4, 16)]


def sample(key, side, steps, size):
    grid = m.Grid(side, side)
    rng = Random(seed("shuttle", key, side, steps))
    boards, draws = grid.sample(rng, steps, size)
    keys = np.random.default_rng(seed("walk", key, side, steps)).bit_generator.random_raw((size, TRIALS))
    return grid, boards, keys, draws


def check(grid, s, stats, paths, cap):
    if np.any(stats[:, 0] < 0) or np.any(stats[:, 1] > cap):
        raise ArithmeticError("invalid refutation or budget")
    for path in paths[stats[:, 0] == 1]:
        if not grid.verify(s, path.tolist()):
            raise ArithmeticError("bad witness")


def grade(grid, boards, keys, tables, fuel):
    stats, digest = [], sha256()
    checked = elapsed = 0.
    for s, t, k in zip(boards, tables, keys, strict=True):
        cap = t.task.steps * fuel
        tick = perf_counter()
        counts, paths = t.solve(k, cap)
        elapsed += perf_counter() - tick
        tick = perf_counter()
        check(grid, s, counts, paths, cap)
        digest.update(paths[counts[:, 0] == 1].tobytes())
        checked += perf_counter() - tick
        stats.append(counts)
    stats = np.array(stats)
    mask = (stats[:, :, 0] @ (1 << np.arange(TRIALS))).tolist()
    hist = np.bincount(stats[:, :, 0].sum(1), minlength=1+TRIALS).tolist()
    return dict(rates=rates(hist), masks=mask, hist=hist, word_digest=digest.hexdigest(),
                replay_s=checked, walk_s=elapsed, false_accepts=0,
                work=stats.sum((0, 1)).tolist())


def trial(side, steps):
    tick = perf_counter()
    grid, boards, keys, draws = sample(KEY, side, steps, SIZE)
    build = perf_counter()
    tasks = [st.compile_task(grid, s) for s in boards]
    result = dict(side=side, steps=steps, draws=draws, sample_s=build-tick,
                  build_s=perf_counter()-build, input=sha256(bytes(x for s in boards for x in s)).hexdigest(),
                  facts=sum(len(t.facts) for t in tasks), events=sum(len(t.events) for t in tasks), arms={})
    for name, (level, fuel) in MODES.items():
        tick = perf_counter()
        tables = [st.prepare(t, level) for t in tasks]
        pre = perf_counter() - tick
        row = grade(grid, boards, keys, tables, fuel)
        row.update(remaining=sum(len(t.ops) for t in tables), test_s=pre, level=level,
                   tests=np.sum([t.work for t in tables], 0).tolist(), factor=fuel)
        result["arms"][name] = row
    print(side, {k: np.round(v["rates"][0]*100, 1).item() for k, v in result["arms"].items()}, flush=True)
    return result


def summarize(rows, name):
    runs = [r["arms"][name] for r in rows]
    star = [max([r["side"] for r in rows if r["arms"][name]["rates"][k] >= .5], default=0)
            for k in range(3)]
    totals = {k: sum(v[k] for v in runs) for k in ("test_s", "walk_s", "replay_s", "false_accepts")}
    return dict(rates=np.mean([v["rates"] for v in runs], 0).tolist(), star=star,
                work=np.sum([v["work"] for v in runs], 0).tolist(),
                tests=np.sum([v["tests"] for v in runs], 0).tolist(), **totals)


def run():
    start = perf_counter()
    st.native()
    build = perf_counter() - start
    rows = [trial(*level) for level in LEVELS]
    result = dict(key=KEY, per_level=SIZE, compiler_s=build, elapsed_s=perf_counter()-start,
                  panels=rows, pooled={k: summarize(rows, k) for k in MODES})
    sources = ("domain.py", "shuttle.py", "shuttle_proof.py", "shuttle_fast.cpp",
               "shuttle_walk.cpp", "shuttle_table.py", "shuttle_trial.py")
    result["sources"] = {s: sha256((HERE/s).read_bytes()).hexdigest() for s in sources}
    with (HERE/f"shuttle-table-{KEY}.json").open("x") as f:
        json.dump(result, f, sort_keys=True, separators=(",", ":"))
        print(file=f)
    for name, v in result["pooled"].items():
        print(name, np.round(v["rates"], 4), v["star"], round(v["test_s"]+v["walk_s"], 2))


if __name__ == "__main__":
    run()
