"""54J. Apply a learned comparison twice. Public Strong screen, one source chain."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from . import shuttle_forks as f, shuttle_ruler as r, shuttle_trial as tr
from . import shuttle_cover as cv, shuttle_table as st
from . import shuttle_fit as fit
from .domain import HERE, seed
from .shuttle_net import Rule

SOURCE, RESET, EXAM = 9376, 9377, 9378
STUDENTS, PER = 8, 6
LADDER = tuple(range(136, 165, 4))
ARMS = ("live", "wins", "early", "flat", "anchor")
CONTROLS = ("wins", "early", "flat", "anchor", "left", "proof", "fast", "numeric",
            "direct", "g0", "g1", "deep", "raw", "skip", "blend", "tuned")
TEMPS = ("g0", "g6", "wins", "left", "numeric", "deep", "raw", "blend", "tuned")


def vector(x):
    return sha256(x.tobytes()).hexdigest()


def train(vectors):
    states = dict.fromkeys(ARMS, r.WIN)
    book = dict(g0=r.WIN)
    rows, banks = [], []
    for g in range(1, 7):
        play, noise, bank, meta = r.session(SOURCE, g, vectors)
        banks.append(bank)
        data, measurements = {}, {}
        for name in ARMS:
            start = r.WIN if name == "flat" else states[name]
            key = vector(start)
            if key not in measurements:
                vals, work = play(start)
                measurements[key] = dict(trial=vals.tolist(), **work)
            record = measurements[key]
            vals = np.array(record["trial"])
            grade = start
            if name in ("wins", "flat"):
                grade = r.WIN
            if name == "early" and g > 2:
                grade = book["g2"]
            if name == "anchor":
                grade = r.unit(start+r.WIN)
            # Flat always samples around the initial rule. It still accumulates
            # the projected gradients, with the same schedule as Live.
            after, jac = r.update(states[name], noise, vals, grade, .45/np.sqrt(g))
            states[name] = after
            data[name] = dict(start=key, grade=grade.tolist(), after=after.tolist(),
                              jac=jac.tolist())
            if name == "live":
                book[f"g{g}"] = after
                if g in (3, 5, 6):
                    prev = book[f"g{g-1}"]
                    for tag, u in (("ext", r.WIN), ("lag", book[f"g{g-2}"])):
                        book[tag+str(g)] = r.update(prev, noise, vals, u, .45/np.sqrt(g))[0]
        rows.append(dict(**meta, arms=data, measurements=measurements))
        print("visit", g, np.round(states["live"], 3),
              "cos wins", round(states["live"]@states["wins"], 4), flush=True)
    book.update({k: states[k] for k in ARMS if k != "live"})
    return book, banks, rows


def deep(examples, vectors, key):
    tick = perf_counter()
    torch.manual_seed(key)
    solver = Rule(vectors)
    opt = torch.optim.AdamW(solver.parameters(), lr=.003)
    data = []
    for graph, known, _, _ in examples:
        y = torch.zeros(len(graph.raw)//2)
        y[torch.as_tensor(known, dtype=torch.long)] = 1.
        data.append((graph, y))
    stats = fit.update(solver, opt, data, key, steps=144)
    solver.eval().requires_grad_(False)
    return (solver, solver.dictionary()), dict(**stats, digest=solver.digest(),
                                               seconds=perf_counter()-tick)


def receive(index, book, banks, vectors):
    key = seed("ruler-reset", RESET, index)
    source, info = f.schoolbook(key, 8, 108, 48)
    tick = perf_counter()
    lab = r.Lab.build(source, vectors)
    teacher = {k: lab.pupil(u) for k, u in book.items()}
    teacher["left"] = lab.reference
    teacher["proof"] = lab.table[:, 1]
    teacher["fast"] = lab.table[:, 2]
    teacher["blend"] = lab.pupil(r.unit(np.r_[1., .5, .25, np.zeros(4)]))
    teacher["tuned"] = lab.pupil(r.unit(np.array([.83, .42, .24, .04, .12, .26, -.06])))
    trained = perf_counter()
    teacher["numeric"] = r.Lab.build(source, None).pupil(r.WIN)
    cheap = perf_counter()
    merged = r.Lab.fit(*(np.concatenate([getattr(a, k) for a in [*banks, lab]])
                         for k in ("x", "y")))
    teacher["direct"] = merged.pupil(r.WIN)
    info.update(train_s=trained-tick, numeric_s=cheap-trained, joint_s=perf_counter()-cheap,
                learner={k: vector(v) for k, v in teacher.items()})
    for k in ("deep", "raw"):
        teacher[k], info[k] = deep(source, r.readout()[0] if k == "deep" else None,
                                   seed("deep", key))
    return teacher, info


def grade(grid, jobs, output, keys, extra=False):
    masks, work, d = [], np.zeros(7, np.int64), sha256()
    solve = replay = 0.
    for j, z, tapes in zip(jobs, output, keys, strict=True):
        cap = 2*j.agent.table.task.steps
        k = tapes.flatten() if extra else tapes[0]
        a = perf_counter()
        result = j.agent.run(k, cap, z)
        b = perf_counter()
        tr.check(grid, j.board, result.stats, result.paths, cap)
        work += result.stats.sum(0)
        d.update(result.paths.tobytes())
        success = result.stats[:, 0].reshape(-1, 16).max(0)
        masks.append(int(success@(1 << np.arange(16))))
        solve += b-a
        replay += perf_counter()-b
    return dict(masks=masks, work=work.tolist(), digest=d.hexdigest(),
                walk_s=solve, replay_s=replay)


def monitor(h, idx, vectors, rules):
    key = seed("ruler-held", EXAM, idx)
    tick = perf_counter()
    grid, jobs, draws = f.tasks(key, 9, h, PER)
    shared = perf_counter()-tick
    rng = np.random.default_rng(seed("ruler-extra", key, h))
    keys = np.stack([np.concatenate((j.keys[None], rng.bit_generator.random_raw((3, 16))))
                     for j in jobs])
    start = perf_counter()
    lm = [r.features(j.graph, vectors) for j in jobs]
    mid = perf_counter()
    raw = [r.features(j.graph, None) for j in jobs]
    feature_time = [mid-start, perf_counter()-mid]
    outcomes = {}
    for name in rng.permutation([*rules, "skip", "extra"]).tolist():
        tick = perf_counter()
        if name in ("skip", "extra"):
            logits = [0.]*len(jobs)
        elif name in ("deep", "raw"):
            net, dictionary = rules[name]
            logits = [net.score(j.graph, dictionary) for j in jobs]
        else:
            xs = raw if name == "numeric" else lm
            logits = [x@rules[name] for x in xs]
        read = perf_counter()-tick
        scales = (("", 5.), ("_soft", 2.), ("_hard", 10.)) if name in TEMPS else (("", 5.),)
        for suffix, strength in scales:
            start = perf_counter()
            z = logits if name in ("skip", "extra") else [r.scale(a, strength) for a in logits]
            elapsed = perf_counter()-start
            row = grade(grid, jobs, z, keys, name == "extra")
            outcomes[name+suffix] = dict(**row, score_s=read+elapsed)
    return dict(arms=outcomes, feature_s=feature_time, draws=draws, test_s=shared,
                tests=np.sum([j.agent.table.work for j in jobs], 0).tolist())


def pool(panels):
    def combine(h, rows):
        table = {}
        for name in rows[0]["arms"]:
            arms = [row["arms"][name] for row in rows]
            masks = sum([a["masks"] for a in arms], [])
            hist = np.bincount([m.bit_count() for m in masks], minlength=17)
            table[name] = dict(masks=masks, rates=tr.rates(hist.tolist()),
                               work=np.sum([a["work"] for a in arms], 0).tolist(),
                               walk_s=sum(a["walk_s"] for a in arms),
                               replay_s=sum(a["replay_s"] for a in arms),
                               score_s=sum(a["score_s"] for a in arms), false_accepts=0,
                               test_s=sum(row["test_s"] for row in rows),
                               tests=np.sum([row["tests"] for row in rows], 0).tolist())
        return dict(side=h, arms=table)

    rows = [combine(h, [p[i] for p in panels]) for i, h in enumerate(LADDER)]
    return rows, {name: tr.summarize(rows, name) for name in rows[0]["arms"]}


def screen(pooled):
    def rate(tag):
        return np.array(pooled[tag]["rates"])

    key = "g6"
    gains = np.array([rate("g"+str(g))[0] for g in range(7)])
    records = gains[1:]-np.maximum.accumulate(gains[:-1]) >= .005
    controls = list(CONTROLS)+[n+t for n in TEMPS if n != key for t in ("_soft", "_hard")]
    ceiling = np.max([rate(n) for n in controls], 0)
    swaps = []
    for g in (3, 5, 6):
        base = [rate(n+str(g))[0] for n in ("lag", "ext")]+[gains[g-1]]
        swaps.append(gains[g]-max(base))
    # Extra pays four times the assignment cap. Require at least parity
    # in addition to explicit margins over single-cap competitors.
    return dict(extra=bool(np.all(rate(key) >= rate("extra"))),
                records=bool(records.sum() >= 3 and records[-2:].any() and gains[-1] == gains.max()),
                swaps=bool(min(swaps) >= .005), lift=[float(v) for v in swaps],
                rates=bool(np.all(rate(key)-ceiling >= [.02, .01, 0])),
                depth=pooled[key]["star"][0] > max(pooled[n]["star"][0] for n in controls),
                safe=all(v["false_accepts"] == 0 for v in pooled.values()))


FILES = ("domain.py", "shuttle.py", "shuttle_proof.py", "shuttle_fast.cpp", "shuttle_walk.cpp",
         "shuttle_table.py", "shuttle_trial.py", "shuttle_step.cpp", "shuttle_message.py",
         "shuttle_clause.py", "shuttle_order.cpp", "shuttle_order.py", "shuttle_jump.cpp",
         "shuttle_jump.py", "shuttle_cover.cpp",
         "shuttle_cover.py", "shuttle_model.py", "shuttle_school.py", "shuttle_net.py",
         "shuttle_fit.py", "shuttle_forks.cpp", "shuttle_forks.py", "shuttle_ruler.py",
         "shuttle_ruler_trial.py", "SHUTTLE_RULER.md")


def run():
    torch.set_num_threads(1)
    out = HERE/f"shuttle-ruler-{EXAM}.json"
    if out.exists():
        raise FileExistsError(out)
    hashes = {s: sha256((HERE/s).read_bytes()).hexdigest() for s in FILES}
    start = perf_counter()
    st.native()
    cv.native()
    f.native()
    compiled = perf_counter()
    vectors, qwen = r.language()
    ready = perf_counter()
    book, banks, log = train(vectors)
    learned = perf_counter()
    pupils, meta = zip(*(receive(i, book, banks, vectors) for i in range(STUDENTS)))
    frozen = perf_counter()
    print("frozen", round(frozen-start, 2), flush=True)
    panels = []
    for i, student in enumerate(pupils):
        panels.append([monitor(h, i, vectors, student) for h in LADDER])
        print("exam", i+1, round(perf_counter()-frozen, 2), flush=True)
    rows, pooled = pool(panels)
    tests = screen(pooled)
    output = dict(keys=[SOURCE, RESET, EXAM], sources=hashes, qwen=qwen, visits=log,
                  rules={k: v.tolist() for k, v in book.items()}, resets=meta,
                  masks=panels, panels=rows, pooled=pooled, gate=tests, per_block=PER,
                  blocks=STUDENTS, build_s=compiled-start, representation_s=ready-compiled,
                  train_s=learned-ready, reset_s=frozen-learned, exam_s=perf_counter()-frozen)
    if not all(sha256((HERE/k).read_bytes()).hexdigest() == v for k, v in hashes.items()):
        raise RuntimeError("source changed during run")
    with out.open("x") as fp:
        print(json.dumps(output, allow_nan=False, sort_keys=True, separators=(",", ":")), file=fp)
    print(tests)


if __name__ == "__main__":
    run()
