"""Check the learned edit choices from the public counts without a model run."""

import json

import numpy as np

from . import editing, editor
from .domain import HERE
from .loop import ARMS
from .pilot import digest, gate, measure


def recount_edits(data):
    results, key = data["results"], data["seed"]
    dev = editing.graphs(key, "scout")+editing.graphs(key, "jury")
    assert data["per_arm"] == editing.work(dev, editing.graphs(key, "monitor"))
    expected = ARMS+("first",) if "editor_test" in data else ARMS
    assert set(results) == set(expected)
    assert digest({a: dict(history=r["history"], seconds=r["seconds"]) for a, r in results.items()}) == data["history_sha256"]
    for arm, row in results.items():
        hist, metrics = row["history"], row["metrics"]
        assert len(hist) == editing.STEPS and len(metrics) == len(hist)+1
        assert metrics[0] == results["strong"]["metrics"][0]
        s, v = editor.START, editor.NEUTRAL
        for m in metrics:
            assert len(m["hits"]) == 72 and m["passes"] == measure(m["hits"], editing.SIZES)
        for g, h in enumerate(hist, 1):
            raw = h["trace"]["raw"]
            assert h["g"] == g and len(raw) == 6
            assert all(all(c in choices for c, choices in zip(x, editor.Writer.grammar, strict=True)) for x in raw)
            edits = [(tuple(x.split()), tuple(y.split())) for x, y in (z.split("|") for z in raw)]
            values = [sum(int(t[:2])*x[editor.CREDIT.index(t[2])] for t in v) for x in h["table"]]
            assert h["changed_editor"] == (min(values) != max(values))
            trials, masks = editor.edit(key, g, s, edits, np.array(values), arm == "flat")
            assert masks == h["masks"]
            candidates = [v]+[e[1] for e in edits]
            assert editing.election(candidates, np.array(h["table"]), h["deleted"]) == h["merit"]
            revise = arm in ("strong", "adaptive") or (arm == "first" and not any(
                earlier["teacher"] for earlier in hist[:g-1]))
            j = max(range(7), key=h["merit"].__getitem__) if revise else 0
            full = arm in ("flat", "strong")
            scores = [[a+c, b+d] for (a, b), (c, d) in zip(h["scout"], h["jury"])] if full else h["scout"]
            i = max(range(7), key=scores.__getitem__)
            assert (i, j) == (h["winner"], h["teacher"])
            assert h["predicted"] == (scores[i][0]-scores[0][0])/(144 if full else 72)
            assert h["realized"] == h["jury"][i][0]/72-h["jury"][0][0]/72
            new = ([s]+trials)[i]
            if new == s:
                assert metrics[g]["hits"] == metrics[g-1]["hits"]
            s, v = new, candidates[j]
            assert s == tuple(h["s"]) and v == tuple(h["v"])
            assert metrics[g]["lost"] == sum(a > 0 and b == 0 for a, b in
                                             zip(metrics[g-1]["hits"], metrics[g]["hits"]))
    assert data["gate"] == gate(results, "changed_editor", active=True)
    if "first" in results:
        assert data["editor_test"] == editing.editor_test(results, editing.check_prefix(results))
    return data["gate"]["passed"]


if __name__ == "__main__":
    for p in sorted(HERE.glob("editing-*.json")):
        print(p.name, "recount agrees, gate passed =", recount_edits(json.loads(p.read_bytes())))
