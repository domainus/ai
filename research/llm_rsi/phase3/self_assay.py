"""An assessor judges edits to its own code. Public, single-pass Tier 1."""
import argparse
import json
from math import comb
from time import perf_counter

import numpy as np

from . import assay as a, offspring
from .domain import HERE, seed
from .patches import Author
from .pilot import ATTEMPTS, digest, measure
from .proposer import SIGN, DIGIT

STEPS = 6
TRAIN = 24
PANELS = 8
GROUP = 8
ARMS = ("self", "static", "flat", "pooled")
REGIMES = {"strong": 8, "short": 2}
EXTRA = len(a.PROBES)*a.WIDTH*a.LIMIT//(len(a.RUNGS)*ATTEMPTS)


class Writer(Author):
    grammar = (SIGN, DIGIT, a.CASES, a.FEATURES)*2+("|",)
    distinct = ()
    window = 320

    def offer(self, key, g):
        text = f"""Draft edit batch {g} for an evaluator of graph search algorithms. Each algorithm tries to find a typed subgraph in a bounded number of vertex choices. Pick the highest sum on practice tests. The ultimate goal is solving many larger planted tasks. Evaluators can also test other evaluators by running the search algorithms they selected.
Each term targets tests P random planted, N no deliberate planting (sometimes impossible), H planted with valid choice last, A all three equally. Features: W win percentage, C unused budget percent, R relative rank favoring fewer steps, D maximum depth percent, F percent steps in second half of tree, E fully exhausted without witness percent.
Propose two signed adjustments. Each is a sign, one digit, a test letter and a feature letter. End with |."""
        return self.draw(key, g, text)[1]


def edits(trace):
    out = []
    for s in trace["raw"]:
        if len(s) != 9 or s[-1] != "|":
            raise ValueError("program")
        pair = (s[:4], s[4:8])
        a.encode(pair)
        out.append(pair)
    if len(out) != Writer.batch:
        raise ValueError("batch")
    return out


def assess(scout, review, rules, judge):
    """The same scoring language at both depths. Keep the first maximum."""
    picks = a.choose(scout, rules)
    profiles = review[np.arange(len(picks))[:, None], picks].sum(0)
    return picks, profiles @ a.encode(judge)


def practice(key, writer):
    current = {r: dict.fromkeys(ARMS, a.START) for r in REGIMES}
    history = []
    for g in range(1, STEPS+1):
        trace = writer.offer(key, g)
        changes = edits(trace)
        school = [a.build(seed(key, "teach", g, i)) for i in range(TRAIN)]
        x = np.array([h.probe("scout") for h in school])
        y = np.array([h.probe("review") for h in school])
        z = np.stack([h.exam("jury", (5, 8, 11, 14), REGIMES["strong"]) for h in school])
        record = dict(draw=trace, data=digest([arr.tolist() for arr in (x, y, z)]))
        for r, n in REGIMES.items():
            record[r] = {}
            for arm, old in current[r].items():
                base = a.START if arm == "flat" else old
                judge = {"self": old, "pooled": a.ALL}.get(arm, a.START)
                rules = [old]+[base+edit for edit in changes]
                picks, scores = assess(x, y, rules, judge)
                challenger = int(scores[1:].argmax())+1
                pair = picks[:, [0, challenger]]
                tests = z[np.arange(TRAIN)[:, None], :, :n, pair]
                wins = (tests <= a.CAP).sum((0, 2, 3))
                costs = tests.sum((0, 2, 3))
                changed = (int(wins[1]), -int(costs[1])) > (int(wins[0]), -int(costs[0]))
                live = rules[challenger] if changed else old
                current[r][arm] = live
                record[r][arm] = dict(live=live, scores=scores.tolist(), challenge=challenger,
                                      wins=wins.tolist(), costs=costs.tolist(), promoted=changed,
                                      decisions=int(np.sum(pair[:, 0] != pair[:, 1])))
        history.append(record)
        print("generation", g, *[record[r]["self"]["wins"] for r in REGIMES], flush=True)
    return history


def stats(hits, prior=None):
    return dict(passes=measure(hits, a.RUNGS), hits=hits.tolist(), gap=0,
                losses=int(np.sum((prior > 0) & (hits == 0))) if prior is not None else 0)


def ceiling(hits):
    """One plan per school, selected separately for each statistic with hindsight."""
    idx = np.arange(len(hits))
    caps = {}
    for k in (1, 4, 16):
        misses = np.array([comb(ATTEMPTS-j, k) for j in range(ATTEMPTS+1)])
        winners = misses[hits].sum(1).argmin(1)
        caps[str(k)] = measure(hits[idx, :, winners], a.RUNGS)[str(k)]["mean"]
    caps["d"] = measure(hits.max(2), a.RUNGS)["1"]["d"]
    return caps


def checks(results):
    last = results["self"][-1]["passes"]
    test = lambda k, arm: results[arm][-1]["passes"][k]
    curve = [d["passes"]["1"]["mean"] for d in results["self"]]
    out = dict(rises=sum(x < y for x, y in zip(curve, curve[1:])) >= 3,
               retained=last["16"]["mean"] >= results["self"][0]["passes"]["16"]["mean"])
    for name in ("static", "flat", "pooled", "mean", "rank", "extra"):
        out[name] = all(last[k]["mean"] >= .02+test(k, name)["mean"] for k in ("1", "4")) and (
            last["1"]["d"] > test("1", name)["d"])
    return out


def reset(key, writer, history):
    rules = {r: {arm: [a.START]+[g[r][arm]["live"] for g in history] for arm in ARMS}
             for r in REGIMES}
    controls = dict(mean=a.ALL, rank=("+3AR",))
    roster = list(dict.fromkeys([x for regime in rules.values() for v in regime.values()
                                 for x in v]+list(controls.values())))
    offers, actions, schools = [], [], []
    for b in range(PANELS):
        trace = writer.offer(seed(key, "virgin", b), 0)
        fresh = [a.START+edit for edit in edits(trace)]
        offers.append(trace)
        for j in range(GROUP):
            h = a.build(seed(key, "reset", b, j), shift=True)
            x = h.probe("scout")
            y = h.probe("review")
            programs = a.choose(x, fresh)
            judges = a.choose(y[programs], roster)
            actions.append(dict(direct=a.choose(x, roster).tolist(), double=programs[judges].tolist(),
                                offers=programs.tolist(),
                                graduates=judges.tolist(), prior=h.prior,
                                evidence=digest([x.tolist(), y.tolist()])))
            schools.append(h)
    lock = digest([roster, offers, actions])
    # No target execution anywhere above this line.
    z = np.stack([h.exam("transfer", a.RUNGS, ATTEMPTS, 2*EXTRA) for h in schools])
    success = (z <= a.CAP).sum(2)
    idx = np.arange(len(schools))
    results = {}
    ceilings = dict(direct=ceiling(success), double=ceiling(
        np.take_along_axis(success, np.array([s["offers"] for s in actions])[:, None, :], 2)))
    for depth, budget in (("direct", EXTRA), ("double", 2*EXTRA)):
        chosen = np.array([a_[depth] for a_ in actions])
        def select(rule):
            return success[idx, :, chosen[:, roster.index(rule)]]
        fixed = {name: [stats(select(rule))] for name, rule in controls.items()}
        fixed["priority"] = [stats(success[idx, :, [s.prior for s in schools]])]
        fixed["extra"] = [stats((z[:, :, :, 0] <= a.CAP+budget).sum(2))]
        for r, v in rules.items():
            table = dict(fixed)
            for arm, path in v.items():
                chain = [select(rule) for rule in path]
                table[arm] = [stats(hits, chain[g-1] if g else None)
                              for g, hits in enumerate(chain)]
            results[f"{r}-{depth}"] = dict(metrics=table, checks=checks(table))
    return dict(roster=roster, offers=offers, actions=actions, lock=lock,
                costs=digest(z.tolist()), successes=success.tolist(), results=results, ceilings=ceilings)


def run(key):
    start = perf_counter()
    config = offspring.start(["ASSAY.md"])
    writer = Writer()
    history = practice(key, writer)
    frozen = digest(history)
    print("history", frozen, flush=True)
    report = reset(key, writer, history)
    calls = STEPS+PANELS
    return dict(key=key, config=config, setup=writer.setup, history=history, frozen=frozen,
                reset=report, seconds=perf_counter()-start,
                model=dict(draws=calls*Writer.batch, padded=calls*Writer.batch*Writer.window,
                           output=calls*Writer.batch*len(Writer.grammar)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    dest = HERE/f"assay-{args.seed}.json"
    if dest.exists():
        raise FileExistsError(dest)
    report = run(args.seed)
    with dest.open("x") as f:
        print(json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)
    for name, entry in report["reset"]["results"].items():
        print(name, entry["checks"])
