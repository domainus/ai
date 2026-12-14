"""54H. Test assigning swaps before ordering them. Public, fixed procedures."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import shuttle_trial as tr, shuttle_order as so, shuttle_table as st
from . import shuttle_cover as cv, shuttle_cover_check as check
from .domain import HERE, seed

KEY, WIDTH, SIZE = 9374, 9, 32
LEVELS = range(132, 164, 4)


def grade(grid, boards, keys, jobs, settings, charge, fuel=2):
    work = []
    walk = replay = 0.
    masks = []
    digest = sha256()
    for board, tapes, job, options in zip(boards, keys, jobs, settings, strict=True):
        cap = fuel*job.table.task.steps
        mask = 0
        for k, args in zip(tapes, options, strict=True):
            tick = perf_counter()
            w = job.run(k, cap, **args)
            stop = perf_counter()
            tr.check(grid, board, w.stats, w.paths, cap)
            digest.update(w.paths[w.stats[:, 0] == 1].tobytes())
            work.append(w.stats.sum(0))
            mask |= int(w.stats[:, 0] @ (1 << np.arange(16)))
            walk += stop-tick
            replay += perf_counter()-stop
        masks.append(mask)
    hist = np.bincount([i.bit_count() for i in masks], minlength=17)
    return dict(rates=tr.rates(hist), masks=masks, word_digest=digest.hexdigest(),
                replay_s=replay, walk_s=walk, test_s=charge, work=np.sum(work, 0).tolist(),
                tests=np.sum([j.table.work for j in jobs], 0).tolist(), false_accepts=0)


def panel(h):
    grid, boards, raw, draws = tr.sample(KEY, WIDTH, h, SIZE)
    rng = np.random.default_rng(seed("cover", KEY, WIDTH, h))
    keys = np.concatenate([raw[:, None], rng.bit_generator.random_raw((SIZE, 3, 16))], axis=1)
    tick = perf_counter()
    tables = [st.prepare(st.compile_task(grid, b), 3) for b in boards]
    proofs = [so.prove(t, WIDTH) for t in tables]
    common = perf_counter()-tick
    tick = perf_counter()
    jobs = [cv.Cover(o) for o in proofs]
    cover = perf_counter()-tick
    tick = perf_counter()
    links = [so.Search(o, WIDTH) for o in proofs]
    link = perf_counter()-tick
    tick = perf_counter()
    messages = [cv.Factor.build(o.table, WIDTH).solve()[-1].sum(1) for o in proofs]
    bp = perf_counter()-tick
    result = {}
    configs = {
        "leaf": [dict(mode="leaf")], "check": [dict(mode="cycle")],
        "skip": [{}], "axis": [dict(axis=True)], "room": [dict(gain=.3)],
        "twice": [{}, dict(axis=True)], "four": [{}, dict(axis=True), dict(gain=.3), {}],
        "long": [{}], "bp": [dict(scale=2.)], "links": [dict(scale=2.)],
        "mix": [dict(scale=i) for i in (2., 0., 2., 0.)],
    }
    for label in rng.permutation(list(configs)).tolist():
        old = label in ("links", "mix")
        plan = configs[label]
        settings = [[dict(score=c["scale"]*p) if "scale" in c else c for c in plan]
                    for p in messages]
        cost = common+(link if old else cover)+(bp if "scale" in plan[0] else 0.)
        result[label] = grade(grid, boards, keys[:, :len(plan)], links if old else jobs,
                              settings, cost, 8 if label == "long" else 2)
    print(h, {k: round(100*v["rates"][0], 1) for k, v in result.items()}, flush=True)
    return dict(side=h, draws=draws, common_s=common, cover_s=cover, links_s=link,
                bp_s=bp, arms=result, execution=list(result),
                boards=sha256(bytes(x for s in boards for x in s)).hexdigest(),
                events=[len(j.table.ops) for j in jobs])


def run():
    path = HERE/f"shuttle-cover-{KEY}.json"
    if path.exists():
        raise FileExistsError(path)
    start = perf_counter()
    cv.native()
    tiny = check.census()
    print(tiny, flush=True)
    tick = perf_counter()
    panels = [panel(h) for h in LEVELS]
    pooled = {name: tr.summarize(panels, name) for name in panels[0]["arms"]}
    files = ("domain.py", "shuttle.py", "shuttle_proof.py", "shuttle_fast.cpp",
             "shuttle_step.cpp", "shuttle_walk.cpp", "shuttle_table.py", "shuttle_clause.py",
             "shuttle_trial.py", "shuttle_jump.cpp", "shuttle_jump.py", "shuttle_message.py",
             "shuttle_order.cpp", "shuttle_order.py", "shuttle_cover.cpp", "shuttle_cover.py",
             "shuttle_cover_check.py", "shuttle_cover_trial.py")
    result = dict(key=KEY, width=WIDTH, per_level=SIZE, census=tiny, census_and_build_s=tick-start,
                  pilot_s=perf_counter()-tick, panels=panels, pooled=pooled,
                  sources={f: sha256((HERE/f).read_bytes()).hexdigest() for f in files})
    with path.open("x") as stream:
        json.dump(result, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        print(file=stream)
    for name, row in pooled.items():
        print(name, np.round(row["rates"], 4), row["star"], round(row["test_s"]+row["walk_s"], 2))


if __name__ == "__main__":
    run()
