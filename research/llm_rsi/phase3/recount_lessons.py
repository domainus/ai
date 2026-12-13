"""Rebuild question evolution and unseen choices from the public Qwen logs."""

import json

import numpy as np

from . import lessons as l
from .influence import analyze


def recount(r):
    key = r["seed"]
    history = {"edit": [], "scratch": []}
    for g in range(l.e.STEPS):
        l.evolve(key, r["practice"][:g+1], history)
    assert l.e.digest([r["practice"], history]) == r["history_sha256"]
    assert l.e.digest(history) == l.e.digest(r["history"])
    assignment = l.assign(key, history, r["support"], r["query"])
    assert assignment == r["selection"]
    assert l.e.digest([r["support"], r["query"], assignment]) == r["choice_sha256"]
    assert all(set(b) == {"parent", "donors"} for b in r["query"])
    assert not np.any(assignment["choices"]["zero"])
    assert np.shape(r["hits"]) == (l.STUDENTS, l.e.N, l.e.N+1, len(l.e.SIZES)*6)
    metrics = l.report(history, assignment, r["hits"])
    assert metrics == r["result"]
    for label, picks in assignment["choices"].items():
        selected = [[r["hits"][b][i][j] for b, menus in enumerate(rows)
                     for i, j in enumerate(menus)] for rows in picks]
        assert [int(np.sum(x)) for x in selected] == metrics["scores"][label]["hits"]
        assert l.e.measure(selected, l.e.SIZES) == metrics["scores"][label]["passes"]
    return analyze(r)


if __name__ == "__main__":
    for p in sorted(l.e.HERE.glob("lessons-*.json")):
        print(p.name, recount(json.loads(p.read_bytes())))
