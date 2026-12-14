"""Public suffix policy iteration and transfer to a new fit with no common weights."""

from hashlib import sha256
from time import perf_counter
import json

import numpy as np

from . import wrap as w, wrap_bank as bank, wrap_teach as t
from .domain import seed

TRAIN, RESET = 9332, 9333
ROUNDS = 6
FIXED = ("base", "first", "strong", "retain")
COMPETE = (*FIXED, "random", "linear", "all")
TRIALS = ("live", *COMPETE)
STEPS = tuple(f"g{i}" for i in range(ROUNDS+1))


def bases():
    draws = json.loads(bank.FILE.read_bytes())["draws"]
    q = bank.columns(draws)
    rng = np.random.default_rng(seed("wrap-alternative", TRAIN))
    choices = np.stack(np.triu_indices(w.D, 1), 1)
    alt = choices[rng.choice(len(choices), len(q), replace=False)]
    return dict(qwen=q, random=alt, linear=[], all=np.stack(np.triu_indices(w.D), 1))


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def report(z):
    return [int(n) for n in z.sum(0)]


def grade(decks, rule):
    rows = [w.play(n, deck, rule) for n, deck in decks]
    return int(sum(p.length.sum() for p in rows)), report(np.vstack([p.work for p in rows]))


def questions(key, widths, size):
    return [t.offer(n, [key, n, pilot], size, t.HAND[pilot], h=10, m=48)
            for n in widths for pilot in ("flat", "diag", "duo")]


def teach(exams, who):
    data = [exam.run(who) for exam in exams]
    return (np.vstack([x for x, _, _ in data]), np.hstack([gap for _, gap, _ in data]),
            report(np.vstack([p.work for _, _, p in data])))


def visit(exams, jury, teacher, state, archive, terms):
    start = perf_counter()
    x, gap, work = teach(exams, teacher)
    archive.append((x, gap))
    candidate = t.fit(np.vstack([u for u, _ in archive]),
                      np.hstack([v for _, v in archive]), terms)
    old, w0 = grade(jury, state)
    new, w1 = grade(jury, candidate)
    winner = candidate if new > old else state
    record = dict(teacher=digest(teacher), inputs=digest(x), target=gap.tolist(),
                  candidate=digest(candidate), rule=digest(winner), old=old, new=new,
                  accepted=new > old, work=work, jury=[w0, w1], seconds=perf_counter()-start)
    return winner, record


def chain():
    terms = bases()
    logs = []
    rule = {k: t.G0 for k in TRIALS}
    archives = {k: [] for k in TRIALS}
    path = {"g0": t.G0}
    for g in range(1, ROUNDS+1):
        key = [TRAIN, g]
        exams = questions(key, (12, 14, 16), 128)
        jury = [(n, w.series(n, [key, "jury"], 128, 10, 48)) for n in (13, 15, 16)]
        teachers = dict(rule, base=t.G0, first=path.get("g1", t.G0),
                        strong=t.HAND["duo"], retain=t.HAND["keep"])
        row = {}
        for name in TRIALS:
            rule[name], row[name] = visit(exams, jury, teachers[name], rule[name],
                                          archives[name], terms.get(name, terms["qwen"]))
        if len({z["inputs"] for z in row.values()}) != 1:
            raise ArithmeticError("the teacher changed its input cues")
        path[f"g{g}"] = rule["live"]
        logs.append(dict(visit=g, arms=row, shared=report(np.vstack([ex.work for ex in exams]))))
        print(g, "jury", {k: (v["old"], v["new"]) for k, v in row.items()}, flush=True)
    return {**path, **{k: rule[k] for k in COMPETE}}, logs


def replace(sources):
    """All teachers return only an integer score difference per pair of unfinished programs."""
    terms = bases()["qwen"]
    exams = questions(RESET, (15, 17), 256)
    rows = {}
    pupils = {}
    for name, rule in sources.items():
        start = perf_counter()
        x, y, work = teach(exams, rule)
        pupil = t.fit(x, y, terms)
        pupils[name] = pupil
        rows[name] = dict(inputs=digest(x), teacher=digest(rule), target=y.tolist(), work=work,
                          rule=digest(pupil), seconds=perf_counter()-start)
    if len({v["inputs"] for v in rows.values()}) != 1:
        raise ArithmeticError("unpaired pupils")
    return pupils, dict(arms=rows, shared=report(np.vstack([ex.work for ex in exams])))
