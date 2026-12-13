"""Recompute public metrics and policy choices from compact pilot records. No MLX."""

import json

from .domain import HERE, INITIAL
from .loop import ARMS, BASE_V, K, offspring
from .pilot import digest, gate, measure, work
from .proposer import GRAMMAR


def recount(data):
    results = data["results"]
    assert set(results) == set(ARMS) and data["per_arm"] == work(data["seed"])
    locked = {}
    for arm in ARMS:
        a = results[arm]
        hist, metrics = a["history"], a["metrics"]
        assert len(hist) == K and len(metrics) == K+1
        assert metrics[0] == results["strong"]["metrics"][0]
        locked[arm] = dict(history=[{k: x for k, x in h.items() if k != "monitor_gain"}
                                    for h in hist], seconds=a["seconds"])
        s, v = INITIAL, BASE_V
        assert metrics[0]["passes"] == measure(metrics[0]["hits"])
        for g, (h, before, after) in enumerate(zip(hist, metrics, metrics[1:]), 1):
            assert h["g"] == g and len(after["hits"]) == 72
            assert after["passes"] == measure(after["hits"])
            assert after["lost"] == sum(a > 0 and b == 0 for a, b in zip(before["hits"], after["hits"]))
            assert h["monitor_gain"] == after["passes"]["1"]["mean"]-before["passes"]["1"]["mean"]
            raw = h["trace"]["raw"]
            assert len(raw) == 6 and all(all(c in choices for c, choices in zip(x, GRAMMAR, strict=True))
                                        for x in raw)
            edits = [(tuple(x.split()), tuple(y.split())) for x, y in (z.split("|") for z in raw)]
            full = arm in ("strong", "flat")
            score = h["jury"] if full else h["scout"]
            i = max(range(7), key=score.__getitem__)
            j = max(range(7), key=h["merit"].__getitem__) if arm in ("adaptive", "strong") else 0
            assert (i, j) == (h["winner"], h["teacher"])
            assert h["predicted"] == (score[i][0]-score[0][0])/(108 if full else 54)
            assert h["realized"] == (h["jury"][i][0]-h["jury"][0][0])/108
            new = offspring(s, edits, data["seed"], g, arm == "flat")[i]
            if new == s:
                assert after["hits"] == before["hits"]
            s, v = new, ([v]+[e[1] for e in edits])[j]
            assert s == tuple(h["s"]) and v == tuple(h["v"])
    assert data["history_sha256"] == digest(locked)
    assert data["gate"] == gate(results)
    return data["gate"]["passed"]


if __name__ == "__main__":
    for p in sorted(HERE.glob("pilot-*.json")):
        print(p.name, "recount agrees, gate passed =", recount(json.loads(p.read_bytes())))
