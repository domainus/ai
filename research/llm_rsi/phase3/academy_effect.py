"""Retrospective interventions on the reviewer, never used to select a compiler."""
import argparse
import json
from time import perf_counter

import numpy as np

from . import academy as study, compiler as c
from .domain import HERE
from .pilot import ATTEMPTS, digest


def field(schools, worlds, actor, n):
    return sum(sum(z.bit_count() for z in c.test(s.learn(actor, "field")[0], w["clients"], n))
               for s, w in zip(schools, worlds, strict=True))


def swap(log, worlds, n):
    """Same incumbent and offers. Intervene on the judge only."""
    schools = [c.School(w["key"], w["support"]) for w in worlds]
    offers = log["candidates"]
    points = [field(schools, worlds, r, n) for r in offers]
    if [points[i] for i in log["trials"]] != log["scores"]:
        raise ValueError("different public trial")
    ranks = np.asarray(log["scout"])
    fixed = [0]+[1+j for j in study.shortlist(ranks, c.G0, 0, "static")]

    def win(ids):
        return max(ids, key=lambda j: (points[j], -j))

    picks = [win(pool) for pool in (log["trials"], fixed, range(len(offers)))]
    if picks[0] != log["pick"]:
        raise ValueError("different winner")
    return dict(points=points, fixed=fixed, picks=picks)


def trace(actors, worlds):
    schools = [c.School(w["key"], w["support"]) for w in worlds]
    totals = []
    for actor in actors:
        by_world = []
        for school, world in zip(schools, worlds, strict=True):
            count = 0
            for k in range(ATTEMPTS):
                plan, _ = school.learn(actor, k)
                success = c.test(plan, world["clients"], study.CLIENTS)
                c.accepts(world, plan, success)
                count += sum(z.bit_count() for z in success)
            by_world.append(count)
        totals.append(by_world)
    return totals


def audit(record):
    # Eligibility comes from the same certified AND/OR clauses as in the trial.
    tic = perf_counter()
    history = study.train(record["practice"], record["traces"])
    for mode in history:
        for arm, log in history[mode].items():
            for row, prev in zip(log, record["history"][mode][arm], strict=True):
                row["seconds"] = prev["seconds"]
    if digest(history) != record["locked"]:
        raise ValueError("history")
    worlds = record["transfer"]
    scheduled, _ = study.prepare(study.policies(history), worlds)
    if digest(scheduled) != record["compiled"] or study.report(scheduled, worlds) != record["results"]:
        raise ValueError("transfer")
    out = {}
    for mode, n in study.MODES.items():
        actors, trials = [], []
        for g, row in enumerate(history[mode]["self"]):
            trials.append(swap(row, record["practice"][g], n))
            actors.extend(row["candidates"])
        scores = np.array(trace(actors, worlds)).reshape(study.STEPS, study.N+1, -1)
        for g, item in enumerate(trials):
            chosen = scores[g, item["picks"]]
            item["transfer"] = scores[g].sum(axis=1).tolist()
            item["self_minus_fixed"] = (chosen[0]-chosen[1]).tolist()
            if chosen[0].sum() != record["results"][f"{mode}.self.{g+1}"]["total"]:
                raise ValueError("policy effect")
        out[mode] = trials
    return dict(comparison="self, fixed G0 reviewer, all offered edits", trials=out,
                seconds=perf_counter()-tic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, type=int)
    seed = parser.parse_args().seed
    data = json.loads((HERE/f"academy-{seed}.json").read_bytes())
    findings = audit(data)
    for regime, series in findings["trials"].items():
        print(regime, [(r["picks"], sum(r["self_minus_fixed"])) for r in series])
    with (HERE/f"review-effect-{seed}.json").open("x") as f:
        json.dump(findings, f, allow_nan=False, indent=1)
        f.write("\n")
