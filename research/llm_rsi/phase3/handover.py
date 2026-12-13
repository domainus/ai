"""Restrict self-control to a prefix. Replay the complete later feedback path."""
from fractions import Fraction as Q

import json
import numpy as np

from . import peer as p, reviewer as r


def limits(x, y):
    """Last overlap with a possible strict win. Entries are realized margins."""
    if np.max(x) > 0:
        raise ValueError("self dominance")
    return max((Q(int(v), int(v-u)) for u, v in zip(x, y, strict=True) if v > 0),
               default=Q(0))


def analyze(d):
    key = d["seed"]
    tests = p.bank(key, d["practice"])
    deployment = p.bank(r.e.seed(key, "deployment"), d["application"])
    final = np.array(d["monitor"]).sum(-1)
    jury = np.array([row["full"] for row in d["practice"]])
    def utility(rule):
        return int(final[deployment.rows, deployment.solve(rule)].sum())

    paths = {}
    for regime, count in p.JURIES.items():
        actual = d["history"][regime]["self"]
        def restricted(stop, fallback):
            current, first = r.INITIAL, None
            for g in range(1, p.STEPS+1):
                if g <= stop:
                    source = "self"
                else:
                    source = fallback
                teacher = {"self": current, "static": r.INITIAL, "first": first or r.INITIAL,
                           "same": current, "specialist": r.MIXTURE}[source]
                row = p.select(key, g, tests, d["drafts"], current, teacher, source)
                def query(ids):
                    return int(jury[np.arange(len(ids)), ids, :count].sum())
                winner = p.decide(tests, p.COUNT*g, current, row, query)
                current = winner["rule"]
                if winner["accepted"] and first is None:
                    first = current
                if g <= stop or stop == 0:
                    assert list(current) == d["history"][regime][source][g-1]["rule"]
            return utility(current)

        def overlap(g):
            row = actual[g-1]
            q = tuple(row["teacher"])
            options = [q]+r.challengers((key, g), r.decode(d["drafts"][g-1]), q)
            x = tests.nominate(q, options, p.COUNT*g, True)
            y = np.array(row["rank"])
            return limits(x[1:]-x[0], y[1:]-y[0])

        steps = range(p.STEPS+1)
        switches = {s: [restricted(g, s) for g in steps]
                    for s in ("static", "first", "same", "specialist")}
        paths[regime] = dict(switches=switches, overlap=[str(overlap(g)) for g in range(1, p.STEPS+1)])
    return paths


def opportunity(d):
    """Hindsight only. Grade all one-step replacements on the observed Self states."""
    key = d["seed"]
    train = p.bank(key, d["practice"])
    school = p.bank(r.e.seed(key, "replication"), d["teaching"])
    serve = p.bank(r.e.seed(key, "deployment"), d["application"])
    target = np.array(d["monitor"]).sum(-1)
    jury = np.array([z["full"] for z in d["practice"]])
    rows = d["choices"]["transfer"]
    payment = np.array([target[serve.rows, row["solvers"]].sum(-1) for row in rows])
    students = [r.challengers((key, "new", i), r.decode(trace))
                for i, trace in enumerate(d["transfer"])]
    def evaluate(rule):
        direct = int(target[serve.rows, serve.solve(rule)].sum())
        ids = [school.nominate(rule, slate, len(school.rows)).argmax() for slate in students]
        return direct, int(payment[np.arange(len(ids)), ids].sum())

    out = {}
    for regime, count in p.JURIES.items():
        path = d["history"][regime]["self"]
        baseline = evaluate(path[0]["rule"])
        offers = []
        for g, row in enumerate(path, 1):
            n = p.COUNT*g
            owner = tuple(row["teacher"])
            rules = [owner]+r.challengers((key, g), r.decode(d["drafts"][g-1]), owner)
            scores = np.array([evaluate(q) for q in rules])
            labels = np.array([jury[train.rows, train.solve(q), :count] for q in rules])
            pay = labels[:, :n].sum((1, 2))
            assert row["pay"] == pay[[0, row["funded"]]].tolist()
            direct, higher = (scores > scores[0]).T
            eligible = pay > pay[0]
            both = direct & higher
            live = labels[:, n-p.COUNT:n].sum((1, 2))
            offers.append(dict(direct=int(direct.sum()), both=int(both.sum()),
                               eligible=int(eligible.sum()), improved=int((eligible & direct).sum()),
                               live_both=int((both & (live > live[0])).sum()),
                               funded=scores[row["funded"]].tolist()))
        assert baseline[1] == d["report"]["hits"][f"{regime}/self/1"]
        out[regime] = offers
    return out


def compare_same(d):
    """The launch record contains teaching ranks for Self and the fixed mix only."""
    key = d["seed"]
    school = p.bank(r.e.seed(key, "replication"), d["teaching"])
    target = np.array(d["monitor"]).sum(-1)
    tally = {}
    for regime in p.JURIES:
        rule = d["history"][regime]["same"][-1]["rule"]
        total = different = 0
        for i, row in enumerate(d["choices"]["transfer"]):
            slate = r.challengers((key, "new", i), r.decode(d["transfer"][i]))
            j = school.nominate(rule, slate, len(school.rows)).argmax()
            different += int(j != np.argmax(row["rank"][f"{regime}/self/0"]))
            total += int(target[np.arange(len(target)), row["solvers"][j]].sum())
        tally[regime] = dict(hits=total, changed=different, code=tuple(rule) != r.INITIAL)
    return tally


if __name__ == "__main__":
    trial = json.loads((r.e.HERE/"crossed-6001.json").read_bytes())
    print(json.dumps(compare_same(trial)))
    print(json.dumps(analyze(trial)))
    print(json.dumps(opportunity(trial)))
