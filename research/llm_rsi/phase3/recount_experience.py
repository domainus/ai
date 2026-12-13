"""Rebuild public inductions, promotions, assignments and metrics without the LLM."""

import json

from . import experience as e
from .domain import HERE, seed
from .induce import induce
from .patches import parents, unpack


def decode(trace):
    return [unpack(s, True) for s in trace["raw"]]


def check_main(key, main):
    base = parents(decode(main["initial"]), seed("lineages", key))
    assert [list(x) for x in base] == main["base"]
    states = e.initialize(base)
    for g, draws in enumerate(main["draws"], 1):
        states[e.SHADOW]["current"] = states["adaptive"]["current"]
        prior = {a: e.propose(s, a) for a, s in states.items()}
        trials = {a: [] for a in states}
        for i, prompt in enumerate(draws):
            saved = {}
            for a, s in states.items():
                row = main["history"][a][g-1]["trials"][i]
                programs, flags = e.slate(a, s["current"][i], decode(prompt),
                                           seed("experience", key, g, i), s["editor"], prior[a])
                assert row["contest"] == flags
                scores = []
                for j, program in enumerate(programs):
                    x = tuple(row[k][j] for k in ("scout", "jury", "credit"))
                    assert saved.setdefault(program, x) == x
                    scores.append((x[0]+(x[1] if a in ("flat", "strong") else 0), -row["residual"][j]))
                assert row["pick"] == scores.index(max(scores))
                trials[a].append(programs)
        for a, s in states.items():
            recorded = main["history"][a][g-1]
            e.fit_stage(s, a, prior[a], trials[a], recorded["trials"])
            assert e.digest(s["history"][-1]) == e.digest(recorded)
    for a in ("adaptive", e.SHADOW):
        assert e.digest(induce(states[a]["memory"])) == e.digest(main["final"][a])


def check_resets(key, main, batches):
    for t, b in enumerate(batches):
        k = seed("experience-reset", key, t)
        starters = parents(decode(b["initial"]), k)
        for i, (p, record) in enumerate(zip(starters, b["records"], strict=True)):
            assert list(p) == record["deployed"]["parent"]
            scores = {}
            for a, rule in e.editors(main).items():
                choices, _ = e.slate(a, p, decode(record["trace"]), seed(k, i), rule, rule)
                for program, pair in zip(choices, record["scout"][a], strict=True):
                    assert scores.setdefault(program, pair) == pair
                assert list(max(choices, key=scores.get)) == record["deployed"][a]


def check_shared(groups):
    """Identical programs in one panel must have identical hit vectors."""
    table = {}
    for programs, row in groups:
        assert e.measure(row["hits"], e.SIZES) == row["passes"]
        for i, (p, hits) in enumerate(zip(programs, row["hits"], strict=True)):
            assert len(hits) == 36
            assert table.setdefault((i, tuple(p)), hits) == hits


def recount(r):
    live = r["main"]
    assert r["history_sha256"] == e.digest(live)
    assert r["reset_sha256"] == e.digest(r["reset"])
    assert r["per_arm"] == e.tokens(1+e.STEPS*e.N, 0)
    assert r["intervention"] == e.tokens(e.TEST_BATCHES*(e.N+1), 0)
    check_main(r["seed"], live)
    check_resets(r["seed"], live, r["reset"])
    check_shared((p, values) for a in e.ARMS for p, values in zip(
        [live["base"]]+[m["deployed"] for m in live["history"][a]], r["paths"][a], strict=True))
    check_shared(([s["deployed"][a] for b in r["reset"] for s in b["records"]], result)
                 for a, result in r["transfer"].items())
    assert r["checks"] == e.decision(r["paths"], r["transfer"], live["history"], r["reset"])
    return r["checks"]["passed"]


if __name__ == "__main__":
    for p in sorted(HERE.glob("experience-*.json")):
        print(p.name, "passes", recount(json.loads(p.read_bytes())))
