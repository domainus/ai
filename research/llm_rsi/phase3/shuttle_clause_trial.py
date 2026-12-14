"""54C. Compare fixed tests and restart schedules on a density ladder."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import shuttle_clause as c, shuttle_split as split, shuttle_table as st, shuttle_trial as a
from .domain import HERE, seed

KEY = 9364
SIDE = 9
STEPS = (112, 116, 120, 124, 128, 132, 136, 140)
SIZE = 48
# Closure, clauses, split rule, restarts, cap per restart.
ARMS = {
    "stay": (3, None, None, 1, 2),
    "rank": (3, "rank", None, 1, 2),
    "axis": (3, "axis", None, 1, 2),
    "both": (3, "both", None, 1, 2),
    "coupled": (5, "rank", None, 1, 2),
    "arc": (6, "rank", None, 1, 2),
    "random": (3, "rank", "random", 1, 2),
    "balanced": (3, "rank", "balanced", 1, 2),
    "long": (3, "rank", None, 1, 8),
    "two": (3, "rank", None, 2, 1),
    "four": (3, "rank", None, 4, 1),
}


def refine(table, side, mode, rng, count=4):
    chosen = set()
    task = table.task
    for _ in range(count):
        pivots = split.Pivots(table, side)
        if mode == "balanced":
            score = (pivots.signs > 0).sum(1) * (pivots.signs < 0).sum(1)
            order = np.argsort(-score, kind="stable")
        elif mode == "random":
            order = rng.permutation(len(pivots.menu))
        else:
            raise ValueError(mode)
        j = next((j for j in order if tuple(pivots.menu[j]) not in chosen), None)
        if j is None:
            break
        chosen.add(tuple(pivots.menu[j]))
        previous = table
        table = pivots.probe(j)
        if table.rejected or table.task is not task:
            raise ArithmeticError("spurious refutation")
        table.work += previous.work
    return table, len(chosen)


def arm(g, jobs, tapes, config):
    level, mode, rule, retries, factor = config
    table_time = walk_time = verify_time = 0.
    masks, clauses, reductions = [], [], []
    total = np.zeros(6, np.int64)
    prep = np.zeros(3, np.int64)
    digest = sha256()
    for (s, t, rng), keys in zip(jobs, tapes, strict=True):
        start = perf_counter()
        table = st.prepare(t, level)
        before = len(table.ops)
        n = 0
        if rule:
            table, n = refine(table, g.width, rule, rng)
        book = c.clauses(table, g.width, mode) if mode else []
        stamp = perf_counter()
        table_time += stamp-start
        cap = t.steps * factor
        stats, paths = table.solve(keys[:retries].ravel(), cap, book)
        tick = perf_counter()
        walk_time += tick-stamp
        a.check(g, s, stats, paths, cap)
        digest.update(paths[stats[:, 0] == 1].tobytes())
        verify_time += perf_counter()-tick
        prep += table.work
        total += stats.sum(0)
        success = stats[:, 0].reshape(retries, a.TRIALS).max(0)
        masks.append(int(success @ (1 << np.arange(a.TRIALS))))
        clauses.append([len(book), sum(map(len, book)), max(map(len, book), default=0)])
        reductions.append([n, before, len(table.ops)])
    hist = np.bincount([v.bit_count() for v in masks], minlength=17).tolist()
    return dict(rates=a.rates(hist), masks=masks, word_digest=digest.hexdigest(),
                test_s=table_time, walk_s=walk_time, replay_s=verify_time, false_accepts=0,
                tests=prep.tolist(), work=total.tolist(), clauses=np.sum(clauses, 0)[:2].tolist(),
                largest=max(x[2] for x in clauses), split=np.sum(reductions, 0).tolist())


def panel(steps):
    start = perf_counter()
    g, boards, first, draws = a.sample(KEY, SIDE, steps, SIZE)
    rng = np.random.default_rng(seed("restarts", KEY, steps))
    keys = np.concatenate((first[:, None], rng.bit_generator.random_raw((SIZE, 3, a.TRIALS))), 1)
    jobs = [(s, st.compile_task(g, s), np.random.default_rng(seed("split", KEY, steps, i)))
            for i, s in enumerate(boards)]
    common = perf_counter()-start
    rows = {k: arm(g, jobs, keys, v) for k, v in ARMS.items()}
    print(steps, [round(100*v["rates"][0], 1) for v in rows.values()], flush=True)
    return dict(steps=steps, draws=draws, common_s=common, arms=rows,
                boards=sha256(bytes(x for s in boards for x in s)).hexdigest())


def run():
    start = perf_counter()
    st.native()
    rows = [panel(h) for h in STEPS]
    pooled = {}
    for name in ARMS:
        out = a.summarize([dict(r, side=r["steps"]) for r in rows], name)
        pooled[name] = out
        print(name, np.round(out["rates"], 4), out["star"], round(out["test_s"]+out["walk_s"], 2))
    files = ("domain.py", "shuttle.py", "shuttle_proof.py", "shuttle_fast.cpp",
             "shuttle_step.cpp", "shuttle_walk.cpp", "shuttle_table.py", "shuttle_clause.py",
             "shuttle_split.py", "shuttle_trial.py", "shuttle_clause_trial.py")
    result = dict(key=KEY, side=SIDE, per_level=SIZE, elapsed_s=perf_counter()-start,
                  configs=ARMS, panels=rows, pooled=pooled,
                  sources={f: sha256((HERE/f).read_bytes()).hexdigest() for f in files})
    with (HERE/f"shuttle-clause-{KEY}.json").open("x") as f:
        json.dump(result, f, sort_keys=True, separators=(",", ":"))
        print(file=f)


if __name__ == "__main__":
    run()
