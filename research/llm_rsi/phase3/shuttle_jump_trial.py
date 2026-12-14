"""54D. Matched two-search budgets and a transfer test for failure explanations."""
from hashlib import sha256
from time import perf_counter
import json

import numpy as np

from . import shuttle_trial as a, shuttle_table as st
from .shuttle_jump import Guide
from .shuttle_message import Factor
from .domain import HERE, seed

KEY, SIDE, SIZE = 9365, 9, 48
LEVELS = range(120, 152, 4)
ARMS = ("old", "joint", "prior", "jump", "sharp", "cool", "tabu", "core", "cause", "last")
FEEDBACK = {"tabu": 2, "core": 3, "cause": 4, "last": 5}


def changes(trace, method):
    # Penalize frequent members of a failure, irrespective of leaf count.
    if method == "last":
        return -2.*(trace[:, :, 5] > 0)
    count = trace[:, :, FEEDBACK[method]]
    return -2.*count / count.max(1, keepdims=True).clip(1)


def masks(a):
    return int(a @ (1 << np.arange(16)))


def exercise(jobs, name):
    work = np.zeros(10, np.int64)
    digest = sha256()
    done, one, two = [], [], []
    raw = np.zeros(4, np.int64)
    solve = check = 0.
    for g, board, guide, keys, bp in jobs:
        tick = perf_counter()
        cap = guide.table.task.steps*2
        x = 0. if name in ("old", "joint") else bp
        if name == "sharp":
            x = x*2
        use = name in FEEDBACK
        flags = dict(jump=use or name == "jump", joint=name != "old")
        a1 = guide.run(keys[0], cap, x, record=use, **flags)
        y = x + changes(a1.trace, name) if use else (x*.5 if name == "cool" else x)
        a2 = guide.run(keys[1], cap, y, **flags)
        tock = perf_counter()
        solve += tock-tick
        for trial in (a1, a2):
            a.check(g, board, trial.stats, trial.paths, cap)
            digest.update(trial.paths[trial.stats[:, 0] == 1].tobytes())
            work += trial.stats.sum(0)
        check += perf_counter()-tock
        i, j = a1.stats[:, 0], a2.stats[:, 0]
        one.append(masks(i))
        two.append(masks(j))
        done.append(masks(i | j))
        if use:
            raw += a1.trace[i == 0, :, 2:6].sum((0, 1))
    hist = np.bincount([m.bit_count() for m in done], minlength=17).tolist()
    return dict(rates=a.rates(hist), masks=done, first=one, second=two,
                work=work.tolist(), failure_events=raw.tolist(), walk_s=solve,
                replay_s=check, word_digest=digest.hexdigest(), false_accepts=0)


def panel(h):
    start = perf_counter()
    g, boards, first, draws = a.sample(KEY, SIDE, h, SIZE)
    rng = np.random.default_rng(seed("again", KEY, SIDE, h))
    keys = np.stack((first, rng.bit_generator.random_raw(first.shape)), 1)
    jobs = []
    build = perf_counter()
    cost = 0.
    for s, tape in zip(boards, keys, strict=True):
        guide = Guide(st.prepare(st.compile_task(g, s), 3), SIDE)
        tick = perf_counter()
        prior = Factor.build(guide.table, SIDE).solve()[-1].sum(1)
        cost += perf_counter()-tick
        jobs.append((g, s, guide, tape, prior))
    common = perf_counter()-build-cost
    rows = {name: exercise(jobs, name) for name in ARMS}
    for name, r in rows.items():
        r.update(test_s=common+(0 if name in ("old", "joint") else cost),
                 tests=np.sum([obj.table.work for _, _, obj, _, _ in jobs], 0).tolist())
        if name in FEEDBACK and r["first"] != rows["jump"]["first"]:
            raise ArithmeticError("different first attempt")
    print(h, [round(100*r["rates"][0], 1) for r in rows.values()], flush=True)
    return dict(steps=h, draws=draws, sample_s=build-start, common_s=common,
                bp_s=cost, arms=rows, input=sha256(bytes(x for s in boards for x in s)).hexdigest())


def run():
    start = perf_counter()
    st.native()
    panels = [panel(h) for h in LEVELS]
    pooled = {k: a.summarize([dict(p, side=p["steps"]) for p in panels], k) for k in ARMS}
    files = ("domain.py", "shuttle.py", "shuttle_proof.py", "shuttle_fast.cpp",
             "shuttle_step.cpp", "shuttle_walk.cpp", "shuttle_table.py", "shuttle_clause.py",
             "shuttle_trial.py", "shuttle_jump.cpp", "shuttle_jump.py", "shuttle_message.py",
             "shuttle_jump_trial.py")
    result = dict(key=KEY, side=SIDE, per_level=SIZE, elapsed_s=perf_counter()-start,
                  panels=panels, pooled=pooled,
                  sources={f: sha256((HERE/f).read_bytes()).hexdigest() for f in files})
    with (HERE/f"shuttle-jump-{KEY}.json").open("x") as f:
        json.dump(result, f, sort_keys=True, separators=(",", ":"))
        print(file=f)
    for name, row in pooled.items():
        print(name, np.round(row["rates"], 4), row["star"], round(row["test_s"]+row["walk_s"], 2))


if __name__ == "__main__":
    run()
