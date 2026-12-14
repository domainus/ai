"""54G. Public first-try gains from proving chronological conflicts."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import shuttle_trial as tr, shuttle_order as so, shuttle_table as st
from .domain import HERE, seed
from .shuttle_jump import Guide
from .shuttle_message import Factor

KEY, WIDTH, SIZE = 9372, 9, 32
LEVELS = range(124, 156, 4)


def grade(grid, boards, keys, jobs, scores, charge, fuel=2):
    work = np.zeros(10, np.int64)
    walk = replay = 0.
    masks = []
    digest = sha256()
    for board, tapes, job, values in zip(boards, keys, jobs, scores, strict=True):
        mask = 0
        cap = fuel * job.table.task.steps
        for tape, weight in zip(tapes, values, strict=True):
            start = perf_counter()
            w = job.run(tape, cap, weight)
            stop = perf_counter()
            tr.check(grid, board, w.stats, w.paths, cap)
            digest.update(w.paths[w.stats[:, 0] == 1].tobytes())
            work += w.stats.sum(0)
            mask |= int(w.stats[:, 0] @ (1 << np.arange(16)))
            walk += stop-start
            replay += perf_counter()-stop
        masks.append(mask)
    hist = np.bincount([i.bit_count() for i in masks], minlength=17)
    return dict(rates=tr.rates(hist), masks=masks, word_digest=digest.hexdigest(),
                replay_s=replay, walk_s=walk, test_s=charge, work=work.tolist(),
                tests=np.sum([j.table.work for j in jobs], 0).tolist(), false_accepts=0)


def build(tables, ordered=None, ranks=False, limit=128):
    proof = []
    start = perf_counter()
    if ordered is None:
        derived = start
        jobs = [Guide(t, WIDTH) for t in tables]
    else:
        proof = [so.prove(t, WIDTH, ordered=ordered, all_ranks=ranks, limit=limit) for t in tables]
        derived = perf_counter()
        jobs = [so.Search(o, WIDTH) for o in proof]
    prepare = perf_counter()
    bp = [Factor.build(j.table, WIDTH).solve()[-1].sum(1) for j in jobs]
    stop = perf_counter()
    data = [dict(initial=o.history[0, :2].tolist(), final=o.history[-1].tolist(),
                 rounds=len(o.history)-1,
                 stable=bool((o.history[-1, :2] == o.history[-2, :2]).all())) for o in proof]
    return jobs, bp, data, prepare-start, stop-prepare, derived-start


def panel(h):
    grid, boards, first, draws = tr.sample(KEY, WIDTH, h, SIZE)
    rng = np.random.default_rng(seed("order", KEY, WIDTH, h))
    keys = np.concatenate([first[:, None], rng.bit_generator.random_raw((SIZE, 3, 16))], axis=1)
    tick = perf_counter()
    tables = [st.prepare(st.compile_task(grid, s), 3) for s in boards]
    common = perf_counter()-tick
    result, info = {}, {}
    for name, opts in (("base", ()), ("weak", (False,)), ("short", (True, False, 4)),
                       ("links", (True,)), ("all", (True, True))):
        jobs, prior, data, prep, bp, derive = build(tables, *opts)
        info[name] = dict(reductions=data, prep_s=prep, bp_s=bp, derive_s=derive)

        def evaluate(label, scales, fuel=2, use=jobs, cost=common+prep+bp):
            scores = [[s*p if s else 0. for s in scales] for p in prior]
            result[label] = grade(grid, boards, keys[:, :len(scales)], use, scores, cost, fuel)

        evaluate(name, [2])
        if name == "base":
            evaluate("long", [2], 8)
            evaluate("two", [2, 1])
            evaluate("four", [2, 1, 2, 1])
        if name == "links":
            evaluate("random", [0], cost=common+prep)
            tick = perf_counter()
            plain = [Guide(j.table, WIDTH) for j in jobs]
            evaluate("delete", [2], use=plain, cost=common+derive+bp+(perf_counter()-tick))
    print(h, {k: round(100*v["rates"][0], 1) for k, v in result.items()}, flush=True)
    return dict(side=h, draws=draws, table_s=common, arms=result, proof=info,
                boards=sha256(bytes(x for s in boards for x in s)).hexdigest())


def run():
    path = HERE/f"shuttle-order-{KEY}.json"
    if path.exists():
        raise FileExistsError(path)
    start = perf_counter()
    st.native()
    panels = [panel(h) for h in LEVELS]
    pooled = {name: tr.summarize(panels, name) for name in panels[0]["arms"]}
    files = ("domain.py", "shuttle.py", "shuttle_proof.py", "shuttle_fast.cpp",
             "shuttle_step.cpp", "shuttle_walk.cpp", "shuttle_table.py", "shuttle_clause.py",
             "shuttle_trial.py", "shuttle_jump.cpp", "shuttle_jump.py", "shuttle_message.py",
             "shuttle_order.cpp", "shuttle_order.py", "shuttle_order_trial.py")
    result = dict(key=KEY, width=WIDTH, per_level=SIZE, elapsed_s=perf_counter()-start,
                  panels=panels, pooled=pooled,
                  sources={f: sha256((HERE/f).read_bytes()).hexdigest() for f in files})
    with path.open("x") as stream:
        json.dump(result, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        print(file=stream)
    for name, row in pooled.items():
        print(name, np.round(row["rates"], 4), row["star"], round(row["test_s"]+row["walk_s"], 2))


if __name__ == "__main__":
    run()
