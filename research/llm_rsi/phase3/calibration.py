"""16A. A single public capacity measurement. No private graph or language model."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import factorial
from random import Random
from time import perf_counter

from . import schedule as s
from .domain import HERE, seed
from .pilot import ATTEMPTS, digest, measure

KEY = 7201
PANEL = 64
PLANS = [(method, n) for n in (29, 33) for method in ("fixed", "bisect")]


def code_bound(n, budget):
    k, r = divmod(budget, n)
    return (k+1)**(n-r)*(k+2)**r


def score(profile, tasks, guesses, key):
    result = []
    for job, samples in zip(tasks, guesses, strict=True):
        prepared = [s.Ready(b) for b in job]
        rows = []
        for a, guess in enumerate(samples):
            length, plan = s.schedule(prepared, guess, seed(key, len(job), a))
            accept = length <= s.deadline(len(job))
            valid = s.check(job, plan, profile)
            if ((valid and len(job) >= 5 and guess != profile and accept)
                    or (guess == profile and accept != valid)):
                raise ArithmeticError("inconsistent witness")
            rows.append((int(valid), int(accept and not valid), int(not accept and valid)))
        result.append(list(map(sum, zip(*rows, strict=True))))
    return result


def platform(i):
    label = seed(KEY, "calibrate", i)
    profile = tuple(Random(label).sample(s.RUNTIME, s.TYPES))
    panels = {}
    for method, budget in PLANS:
        replies = s.calibrate(profile, budget, method)
        count, decode = s.matching(s.TYPES, replies)
        rng = Random(seed(label, "decoder"))
        guesses = [[decode(rng.randrange(count)) for _ in range(ATTEMPTS)] for _ in s.RUNGS]
        panels[f"{method}{budget}"] = dict(replies=replies, count=count, guesses=guesses)
    lock = digest(panels)
    tasks = [s.graph(seed(label, "task", m), m) for m in s.RUNGS]
    for row in panels.values():
        t = perf_counter()
        guesses = row.pop("guesses")
        row["outcomes"] = score(profile, tasks, guesses, label)
        row["schedule_s"] = perf_counter()-t
    return dict(profile=profile, lock=lock, panels=panels)


def report(rows):
    results = {}
    for method in rows[0]["panels"]:
        data = [r["panels"][method] for r in rows]
        hits = [[c for c, _, _ in x["outcomes"]] for x in data]
        fp = sum(f for r in data for _, f, _ in r["outcomes"])
        fn = sum(f for r in data for _, _, f in r["outcomes"])
        results[method] = dict(passes=measure(hits, s.RUNGS), false_yes=fp, false_no=fn,
                               gap=(fp-fn)/(len(rows)*ATTEMPTS*len(s.RUNGS)),
                               identified=sum(row["count"] == 1 for row in data),
                               expected_exact=sum(1/x["count"] for x in data)/len(rows))
    def p(arm):
        return results[arm]["passes"]["1"]
    hard = sum(p("bisect33")["rung"][-2:])-sum(p("fixed33")["rung"][-2:])
    return results, dict(hard=hard/2 > .10, room=p("bisect33")["mean"]-p("bisect29")["mean"] > .05)


def run():
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(platform, range(PANEL)))
    totals, predictions = report(rows)
    print(json.dumps(totals, indent=2), predictions)
    record = dict(seed=KEY, plans=PLANS, rungs=s.RUNGS, profiles=factorial(s.TYPES),
                  sources={f: sha256((HERE/f).read_bytes()).hexdigest()
                           for f in ("schedule.py", "calibration.py", "domain.py", "pilot.py", "SCHEDULING.md")},
                  seconds=perf_counter()-start, results=totals, checks=predictions, rows=rows)
    with (HERE/f"calibration-{KEY}.json").open("x") as out:
        json.dump(record, out, sort_keys=True, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    run()
