"""Public intervention on a frozen panel. No refitting and no extra model draws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from .academy import tasks, EXAMS
from .compiler import School, test, accepts
from .docket import CLIENTS, RUNGS
from .domain import HERE
from .exposure import evaluate
from .pilot import ATTEMPTS, digest

BUDGETS = (48, 192)
SOURCE = "academy-6201.json"


def deploy(actor, schools):
    return [[s.learn(actor, k)[0] for k in range(ATTEMPTS)] for s in schools]


def discharge(plans, worlds):
    grades = []
    for world, group in zip(worlds, plans, strict=True):
        for plan in group:
            z = test(plan, world["clients"], CLIENTS)
            accepts(world, plan, z)
            grades.extend([[u >> i & 1 for i in range(CLIENTS)] for u in z])
    return np.array(grades, dtype=np.int8)


def population(worlds, actors, phase):
    tic = perf_counter()
    schools = [School(z["key"], z["support"]) for z in worlds]
    programs = list(dict.fromkeys(r for row in actors for r in row))
    plans = [deploy(a, schools) for a in programs]
    lock = digest(plans)
    masks = {a: np.asarray(p).reshape(-1).tolist() for a, p in zip(programs, plans, strict=True)}
    grades = {a: discharge(p, worlds) for a, p in zip(programs, plans, strict=True)}
    rows = []
    for i, batch in enumerate(actors, 3):
        for j, rival in enumerate(batch[1:], 1):
            parent = batch[0]
            d = grades[rival]-grades[parent]
            entry = evaluate(masks[parent], masks[rival], d, BUDGETS)
            rows.append(dict(g=i, offer=j, **entry))
    if len(masks[programs[0]]) != len(worlds)*len(RUNGS)*ATTEMPTS:
        raise ValueError("population")
    print(phase, len(programs), len(rows), "comparisons", round(perf_counter()-tic, 1))
    return dict(locked=lock, rows=rows)


def cross(probe, transfer):
    for x, y in zip(probe, transfer, strict=True):
        if (x["g"], x["offer"]) != (y["g"], y["offer"]):
            raise ValueError("wrong comparison")
        delta = float(F(y["target"]))
        for values in x["table"].values():
            for row in values["values"]:
                row.append(max(delta, 0)-delta*row[1])


def run(key, workers):
    start = perf_counter()
    parent = json.loads((HERE/SOURCE).read_bytes())
    actors = [[tuple(r) for r in h["candidates"]] for h in parent["history"]["strong"]["self"][2:]]
    files = [SOURCE, "EXPOSURE.md", "active.py", "exposure.py", "compiler.py", "academy.py",
             "docket.py", "catalog.py", "partitions.cpp", "obstruction.py", "refutation.py",
             "wheels.py", "domain.py", "pilot.py"]
    record = dict(key=key, source={f: sha256((HERE/f).read_bytes()).hexdigest() for f in files},
                  budgets=BUDGETS, columns=["variance", "promote", "regret", "probe_to_transfer_only"])
    with ProcessPoolExecutor(workers) as pool:
        for phase in ("probe", "transfer"):
            worlds = tasks(pool, key, phase == "transfer", EXAMS)
            record[phase] = dict(worlds=worlds, **population(worlds, actors, phase))
    cross(record["probe"]["rows"], record["transfer"]["rows"])
    record["seconds"] = perf_counter()-start
    with (HERE/f"active-{key}.json").open("x") as f:
        json.dump(record, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print("elapsed", record["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.seed, args.workers)
