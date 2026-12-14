"""54F. Freeze all source rules and recipients before making the public monitor."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from . import shuttle_meta as m, shuttle_practice as p, shuttle_school as s
from . import shuttle_trial as tr, shuttle_update as u
from .domain import HERE

KEY = 9370
LEVELS = range(124, 149, 4)
COUNT = 28
STATIC = ("adam", "polar", "scalar", "first", "third", "length")
CHEAP = ("g0", "g1", "small", "fast", "simple", "ortho", "uniform", "numeric", "direct")


def grade(jobs, pupils, data, scale):
    stats, digest = [], sha256()
    infer = walk = replay = 0.
    spread = []
    for i, (job, x) in enumerate(zip(jobs, data, strict=True)):
        start = perf_counter()
        z = u.scores(pupils[i % 2], x).numpy().astype(float)
        sd = z.std()
        if not sd > 1e-8:
            raise ArithmeticError("constant scores")
        spread.append(sd)
        scores = (z-z.mean())*(scale/sd)
        tick = perf_counter()
        result = job.walk.run(job.keys, 2*job.length, scores)
        done = perf_counter()
        tr.check(job.grid, job.board, result.stats, result.paths, 2*job.length)
        digest.update(result.paths[result.stats[:, 0] == 1].tobytes())
        stats.append(result.stats)
        infer += tick-start
        walk += done-tick
        replay += perf_counter()-done
    stats = np.stack(stats)
    flags = stats[:, :, 0]
    hist = np.bincount(flags.sum(1), minlength=17)
    return dict(masks=(flags@(1 << np.arange(16))).tolist(), rates=tr.rates(hist.tolist()),
                tests=np.sum([j.walk.table.work for j in jobs], 0).tolist(),
                work=stats.sum((0, 1)).tolist(), word_digest=digest.hexdigest(),
                test_s=infer, walk_s=walk, replay_s=replay, sd=float(np.mean(spread)),
                scale=scale, false_accepts=0)


@torch.no_grad()
def monitor(h, fits, book, norm, raw):
    tick = perf_counter()
    jobs = s.panel(KEY, 9, h, COUNT)
    build = perf_counter()-tick
    data, cost = {}, {}
    for numeric in (True, False):
        start = perf_counter()
        table, adjust = (None, raw) if numeric else (book, norm)
        data[numeric] = [p.normalize(p.features(j.graph, table), adjust) for j in jobs]
        cost[numeric] = perf_counter()-start
    rows = {}
    for arm, (pupils, numeric) in fits.items():
        scales = (6., 3., 9.) if arm in ("g0", "g6", "adam", "numeric", "direct") else (6.,)
        for scale in scales:
            name = arm+{6.: "", 3.: "_soft", 9.: "_hard"}[scale]
            row = grade(jobs, pupils, data[numeric], scale)
            row["test_s"] += build+cost[numeric]
            rows[name] = row
    print(h, {k: round(rows[k]["rates"][0]*100, 1) for k in ("g0", "g6", "adam", "direct")},
          flush=True)
    return dict(side=h, width=9, build_s=build, arms=rows,
                board_digest=sha256(bytes(x for j in jobs for x in j.board)).hexdigest())


def screen(pool):
    g = pool["g6"]
    track = np.array([pool[f"g{i}"]["rates"][0] for i in range(7)])
    records = np.diff(np.maximum.accumulate(track)) >= .005
    controls = STATIC+CHEAP+tuple(k for k in pool if "_" in k and not k.startswith("g6"))
    lead = np.array(g["rates"])-np.max([pool[k]["rates"] for k in controls], 0)
    gates = dict(growth=records.sum() >= 3 and records[-2:].any() and track[-1] >= track.max(),
                 pass1=lead[0] >= .02, pass4=lead[1] >= .01, pass16=lead[2] >= 0,
                 frontier=g["star"][0] > max(pool[k]["star"][0] for k in controls),
                 safe=all(row["false_accepts"] == 0 for row in pool.values()))
    return dict(passed=all(gates.values()), checks={k: bool(v) for k, v in gates.items()},
                margins=lead.tolist(), controls=controls)


def run():
    path = HERE/f"shuttle-update-{KEY}.json"
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    tick = perf_counter()
    book, meta = p.dictionary()
    table_s = perf_counter()-tick
    rules, src, norm, train, check = m.source(book)
    fits, recipients, raw = m.reset(rules, book, norm, train, check)
    del train, check
    panels = [monitor(h, fits, book, norm, raw) for h in LEVELS]
    pool = {k: tr.summarize(panels, k) for k in panels[0]["arms"]}
    report = screen(pool)
    files = ("domain.py", "shuttle.py", "shuttle_proof.py", "shuttle_table.py",
             "shuttle_clause.py", "shuttle_fast.cpp", "shuttle_step.cpp", "shuttle_walk.cpp",
             "shuttle_jump.cpp", "shuttle_jump.py", "shuttle_message.py", "shuttle_trial.py",
             "shuttle_school.py", "shuttle_net.py", "shuttle_model.py", "factor_model.py",
             "shuttle_ballot.cpp", "shuttle_ballot.py", "shuttle_practice.py",
             "shuttle_update.py", "shuttle_meta.py", "shuttle_update_trial.py")
    result = dict(source=m.SOURCE, reset=m.RESET, key=KEY, qwen=meta, table_s=table_s,
                  table_digest=m.digest(book), elapsed_s=perf_counter()-tick, fit=src,
                  recipients=recipients, panels=panels, pooled=pool, screen=report,
                  sources={f: sha256((HERE/f).read_bytes()).hexdigest() for f in files})
    with path.open("x") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
        print(file=stream)
    print(report)
    for k, row in pool.items():
        print(k, np.round(row["rates"], 4), row["star"])


if __name__ == "__main__":
    run()
