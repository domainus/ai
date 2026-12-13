"""Transfer only the question program, then erase it too after one new revision."""
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np

from . import advisers as a, adviser_editor as editor, crew, gradient_trial as trials
from .domain import HERE, seed
from .gradient_rule import fingerprint
from .market_trial import save
from .offspring import start
from .pilot import digest
from .profile_batch import dot, unit

KEY = editor.KEY
BANK, PANELS, FRESH = 64, 192, 256


def bank(key):
    rng = np.random.default_rng(seed(key, "replacements"))
    codes = [a.START]
    while len(codes) < BANK:
        x = "".join(rng.choice(list(editor.DIGITS), len(a.SLOTS)))
        if x not in codes:
            codes.append(x)
    rows = rng.random((PANELS, BANK-1)).argsort(1)[:, :6]+1
    return codes, np.column_stack((np.zeros(PANELS, dtype=int), rows))


def reset(key, scripts):
    menu, ids = bank(key)
    practice = a.lessons(seed(key, "child development"), FRESH)
    scores = np.array([editor.assess(c, practice)[0] for c in menu])
    jury = a.contests(seed(key, "child election"), scores[ids])
    site = a.lessons(seed(key, "deployment"), PANELS)
    offers, direct, second = {}, {}, {}
    vectors = {}
    for code in dict.fromkeys([*menu, *scripts.values()]):
        w, trace = a.run(code, site)
        vectors[code] = unit(w)
    rows = np.arange(PANELS)
    stack = np.stack([vectors[c] for c in menu])
    for label, code in scripts.items():
        w, trace = a.run(code, jury)
        selected = ids[rows, w.argmax(1)]
        direct[label] = vectors[code]
        second[label] = stack[selected, rows]
        offers[label] = dict(chosen=selected.tolist(), quality=float(scores[selected].mean()),
                             regret=float((scores[ids].max(1)-scores[selected]).mean()),
                             tests=trace[..., 1].sum(0).tolist(), choices=fingerprint(trace),
                             direct=float(dot(direct[label], site.target).mean()),
                             child=float(dot(second[label], site.target).mean()))
    best = ids[rows, scores[ids].argmax(1)]
    second["best"] = stack[best, rows]
    direct["known"] = unit(a.run(a.START, site, privileged=True)[0])
    for group in (direct, second):
        group["extra"] = group["G0"]
    return site.target, direct, second, dict(bank=menu, ids=ids.tolist(), merits=scores.tolist(),
                                             decisions=offers)


def grade(key, truth, direct, second):
    all_grades = {f"{level}/{k}":x for level, data in (("direct", direct), ("child", second))
                  for k, x in data.items()}
    unique, links = {}, {}
    for name, x in all_grades.items():
        ident = fingerprint(x)+("/double" if name.endswith("/extra") else "")
        links[name] = ident
        unique[ident] = x
    budget = {n:4 for n in unique if n.endswith("/double")}
    jobs = [(seed(key, i, "public jobs"), u, {a:v[i] for a, v in unique.items()},
             trials.RUNGS, budget) for i, u in enumerate(truth)]
    with ThreadPoolExecutor(7) as pool:
        result = trials.solve(pool, jobs)
    return {name:result[i] for name, i in links.items()}, len(unique)


def screen(level, mode, scores):
    def value(a, k, field="mean"):
        return scores[level+"/"+a]["passes"][k][field]
    labels = ["G0"]+[mode+str(i) for i in range(1, 7)]
    rivals = ("strongflat6", "strongopen6", "strongrandom6") if mode == "strong" else (
        "static6", "first6", "race6", "flat6", "open6", "random6")
    controls = ("G0", "extra", "hand", *rivals)
    verdict = {}
    for k in ("1", "4"):
        path = [value(a, k) for a in labels]
        verdict["rises"+k] = sum(x < y for x, y in zip(path, path[1:])) >= 3
        verdict["beats"+k] = all(path[-1]-value(a, k) >= .02 for a in controls)
    verdict["depth"] = all(value(labels[-1], "1", "d") > value(a, "1", "d") for a in controls)
    verdict["retains"] = value(labels[-1], "16") >= value("G0", "16")
    return verdict


def main():
    path, reset_path, dest = (HERE/f"adviser-{name}-{KEY}.json" for name in ("rules", "reset", "hits"))
    if any(p.exists() for p in (path, reset_path, dest)):
        raise FileExistsError("spent")
    t = perf_counter()
    crew.kernel()
    parent = start(["ADVISERS.md"])
    writer = editor.Writer()
    history, work = editor.learn(KEY, writer)
    parent.update(seed=KEY, history=history, work=work, setup=writer.setup, seconds=perf_counter()-t)
    save(path, parent)
    print("Learn", digest(parent), work)
    read = json.loads(path.read_text())
    scripts = editor.exports(read["history"])
    truth, direct, second, record = reset(KEY, scripts)
    record.update(parent=digest(read), scripts=scripts, seconds=perf_counter()-t)
    save(reset_path, record)
    for name, v in record["decisions"].items():
        print(name, scripts[name], *(round(v[k], 4) for k in ("direct", "quality", "regret", "child")))
    scores, count = grade(KEY, truth, direct, second)
    verdict = {level+"/"+mode:screen(level, mode, scores) for level in ("direct", "child")
               for mode in ("strong", "self")}
    chosen = record["decisions"]
    verdict["second_use"] = dict(changed=any(e["grader"] != a.START for e in history["self"]),
                                 merit=chosen["self6"]["quality"]-chosen["static6"]["quality"] >= .02)
    elapsed = perf_counter()-t
    save(dest, dict(seed=KEY, reset=digest(record), scores=scores, unique=count, screen=verdict,
                    seconds=elapsed))
    for label, result in scores.items():
        print(label, result["work"][0], result["passes"]["1"]["d"])
    print(verdict, elapsed)


if __name__ == "__main__":
    main()
