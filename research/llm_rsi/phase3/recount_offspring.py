"""Rebuild every public crossover and choice from the compact sample record."""

import json
from .domain import HERE, seed
from .offspring import N, STEPS, TEST_BATCHES, candidates, digest, summarize, tokens
from .patches import parents, unpack


def material(row, key, rules):
    originals, donors = [[unpack(s, True) for s in row["trace"][name]["raw"]]
                         for name in ("parent", "donor")]
    base = parents(originals, key)
    slates = candidates(base, donors, rules, key)
    seen, returned = {}, []
    for parent, problem in zip(slates, row["scout"], strict=True):
        winners = []
        for slate, scores in zip(parent, problem, strict=True):
            for program, score in zip(slate, scores, strict=True):
                assert seen.setdefault(program, score) == score
            winners.append(slate[scores.index(max(scores))])
        returned.append(winners)
    return base, returned, len(seen)


def recount(row):
    assert row["history_sha256"] == digest(row["history"])
    assert row["decisions_sha256"] == digest(row["batches"])
    assert row["discovery"] == tokens(2*STEPS, STEPS)
    assert row["reset"] == tokens(2*TEST_BATCHES, 0)
    assert len(row["history"]) == STEPS and len(row["batches"]) == TEST_BATCHES
    live, single = (), ()
    counts = []
    for g, event in enumerate(row["history"], 1):
        updates = [unpack(s, False) for s in event["trace"]["editor"]["raw"]]
        rules = [live]+[live+u for u in updates]+[single]+updates
        _, wins, num = material(event, seed(row["seed"], "practice", g), rules)
        seen = {}
        for winners, hits in zip(wins, event["hits"], strict=True):
            for policy, n in zip(winners, hits, strict=True):
                assert 0 <= n <= 72 and seen.setdefault(policy, n) == n
        counts.extend([num, len(seen)])
        points = [sum(col) for col in zip(*event["hits"], strict=True)]
        i = points.index(max(points[:N+1]))
        j = points.index(max(points[N+1:]), N+1)
        assert event["total"] == points and event["pick"] == [i, j]
        live, single = rules[i], rules[j]
        assert list(live) == event["live"] and list(single) == event["single"]
    rules = [()]+[tuple(event["live"]) for event in row["history"]]+[single, None]
    checks = []
    for t, (b, cells) in enumerate(zip(row["batches"], row["hits"], strict=True)):
        base, wins, num = material(b, seed(row["seed"], "reset", t), rules)
        counts.append(num)
        seen = {}
        for i, hits in enumerate(cells):
            programs = [base[i]]+wins[i]
            assert [list(p) for p in programs] == b["deployed"][i]
            for policy, h in zip(programs, hits, strict=True):
                assert len(h) == 36 and seen.setdefault(policy, h) == h
        checks.append(len(seen))
    assert counts+checks == [x["runs"] for x in row["cost"]]
    assert summarize(row["batches"], row["hits"], row["history"]) == row["result"]
    return row["result"]["passed"]


if __name__ == "__main__":
    for path in sorted(HERE.glob("offspring-*.json")):
        print(path.name, "reset gate", recount(json.loads(path.read_bytes())))
