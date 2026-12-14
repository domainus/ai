"""Run the 54E Strong pilot. The transfer monitor is read only after all fits."""
from hashlib import sha256
from time import perf_counter
import json

import numpy as np
import torch

from . import shuttle_fit as fit, shuttle_school as school, shuttle_table as table
from . import shuttle_trial as tr
from .domain import HERE, seed
from .shuttle_net import readout

MONITOR = 9367
RUNG = range(128, 153, 4)
COUNT = 40
BASE = ("g0", "bp", "fixed", "early", "witness", "witnesshot", "witnesscold",
        "wins", "g1", "g1hot", "g1cold")


def grade(jobs, rule, scale, extra=False):
    digest = sha256()
    stats = np.zeros(10, np.int64)
    masks = []
    tick = perf_counter()
    book = rule.dictionary() if rule is not None else None
    extra_keys = np.random.default_rng(seed("extra", MONITOR, jobs[0].length))
    inference = perf_counter()-tick
    walk = replay = 0.
    for job in jobs:
        keys = job.keys
        if extra:
            keys = np.concatenate([keys, extra_keys.bit_generator.random_raw(16)])
        tick = perf_counter()
        z = job.prior if rule is None else rule.score(job.graph, book)
        score = z*scale
        ready = perf_counter()
        result = job.walk.run(keys, 2*job.length, score)
        done = perf_counter()
        tr.check(job.grid, job.board, result.stats, result.paths, 2*job.length)
        digest.update(result.paths[result.stats[:, 0] == 1].tobytes())
        inference += ready-tick
        walk += done-ready
        replay += perf_counter()-done
        stats += result.stats.sum(0)
        wins = result.stats[:, 0].reshape(-1, 16).max(0)
        masks.append(int(wins @ (1 << np.arange(16))))
    hist = np.bincount([m.bit_count() for m in masks], minlength=17).tolist()
    return dict(masks=masks, word_digest=digest.hexdigest(), rates=tr.rates(hist),
                work=stats.tolist(), tests=np.sum([j.walk.table.work for j in jobs], 0).tolist(),
                inference_s=inference, walk_s=walk, replay_s=replay, false_accepts=0)


def monitor(h, rules):
    tick = perf_counter()
    jobs = school.panel(MONITOR, 9, h, COUNT)
    build = perf_counter()-tick
    arms = {}
    for name, (rule, scale) in rules.items():
        row = grade(jobs, rule, scale, name == "extra")
        row["test_s"] = build+row["inference_s"]
        arms[name] = row
    print(h, {k: round(v["rates"][0]*100, 1) for k, v in arms.items()}, flush=True)
    return dict(steps=h, width=9, build_s=build, arms=arms,
                board_digest=sha256(bytes(x for j in jobs for x in j.board)).hexdigest())


def screen(pooled):
    g = pooled["g6"]
    best = np.max([pooled[k]["rates"] for k in BASE], 0)
    lead = np.array(g["rates"])-best
    track = np.array([pooled[f"g{i}"]["rates"][0] for i in range(7)])
    records = np.diff(np.maximum.accumulate(track)) >= .005
    gates = dict(records=records.sum() >= 3 and records[-2:].any(),
                 pass1=lead[0] >= .02, pass4=lead[1] >= .01, pass16=lead[2] >= 0,
                 frontier=g["star"][0] > max(pooled[k]["star"][0] for k in BASE),
                 calibration=all(x["false_accepts"] == 0 for x in pooled.values()))
    return dict(checks={k: bool(v) for k, v in gates.items()}, passed=all(gates.values()),
                extra=g["rates"][0]-pooled["extra"]["rates"][0],
                language=g["rates"][0]-pooled["numeric"]["rates"][0])


def run():
    torch.set_num_threads(1)
    start = perf_counter()
    table.native()
    vectors, qwen = readout()
    tick = perf_counter()
    practice = [school.panel(fit.KEY, 8, length, fit.JOBS) for length in fit.PRACTICE]
    preparation = perf_counter()-tick
    rows, rules = {}, {"g0": (None, 2.), "bp": (None, 1.), "extra": (None, 2.)}
    for arm in fit.ARMS:
        history, rows[arm] = fit.fit(arm, practice, vectors)
        if arm == "live":
            rules.update({f"g{i}": (net, 1.5) for i, net in enumerate(history, 1)})
        else:
            rules[arm] = (history[-1], 1.5)
        if arm != "numeric" and history[0].digest() != rows["live"][0]["digest"]:
            raise ArithmeticError("unpaired initialization")
    if [r["digest"] for r in rows["early"][:3]] != [r["digest"] for r in rows["live"][:3]]:
        raise ArithmeticError("unpaired freeze control")
    del practice
    for arm in ("g1", "g6", "witness"):
        rules[arm+"hot"] = (rules[arm][0], .75)
        rules[arm+"cold"] = (rules[arm][0], 3.)
    panels = [monitor(h, rules) for h in RUNG]
    pooled = {k: tr.summarize([dict(p, side=p["steps"]) for p in panels], k) for k in rules}
    report = screen(pooled)
    files = ("domain.py", "shuttle.py", "shuttle_proof.py", "shuttle_table.py",
             "shuttle_clause.py", "shuttle_fast.cpp", "shuttle_walk.cpp", "shuttle_step.cpp",
             "shuttle_jump.cpp", "shuttle_jump.py", "shuttle_message.py", "shuttle_trial.py",
             "factor_model.py", "shuttle_model.py", "shuttle_school.py", "shuttle_net.py",
             "shuttle_fit.py", "shuttle_learn.py")
    data = dict(key=fit.KEY, exam=MONITOR, qwen=qwen, common_s=preparation, elapsed_s=perf_counter()-start,
                fit=rows, panels=panels, pooled=pooled, screen=report,
                sources={f: sha256((HERE/f).read_bytes()).hexdigest() for f in files})
    with (HERE/f"shuttle-learn-{MONITOR}.json").open("x") as stream:
        json.dump(data, stream, allow_nan=False, sort_keys=True, separators=(",", ":"))
        print(file=stream)
    print(report)
    for name, v in pooled.items():
        print(name, np.round(v["rates"], 4), v["star"], round(v["walk_s"]+v["test_s"], 2))


if __name__ == "__main__":
    run()
