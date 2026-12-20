"""Recount the 54K public comparison without fitting or running any solver."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .shuttle_ruler_check import budget, rates

HERE = Path(__file__).resolve().parent
PROOFS = ("links", "one", "delete", "both", "path")
ORDERS = ("skip", "deep", "raw")


def check(data):
    if not __debug__:
        raise RuntimeError("enable assertions")
    assert data["keys"] == [9380, 9381] and data["size"] == 24
    assert {"shuttle_corridor.cpp", "shuttle_corridor_trial.py", "shuttle_cover_trial.py",
            "shuttle_ruler_trial.py", "shuttle_table.py"} <= data["sources"].keys()
    for name, digest in data["sources"].items():
        assert Path(name).name == name and sha256((HERE/name).read_bytes()).hexdigest() == digest
    names = {p+"_"+k for p in PROOFS for k in ORDERS} | {"links_"+k+"_four" for k in ORDERS}
    panels = data["panels"]
    assert data["pooled"].keys() == names and [p["side"] for p in panels] == list(range(136, 165, 4))
    scores = {}
    for p in panels:
        assert p["arms"].keys() == names and sorted(p["order"]) == sorted(names)
        events = np.array([p["events"][k] for k in PROOFS])
        assert events.shape == (5, 24) and (events >= p["side"]).all()
        assert np.all(events[0] >= events[1]) and np.all(events[1] >= events[2])
        assert np.array_equal(events[2], events[4])
        run = p["refinement"]["path"]
        for i, (n, changed) in enumerate(zip(run["steps"], run["changed"], strict=True)):
            assert 1 <= n <= 128 and (changed == 0 or n == 128)
            assert changed or events[4, i] <= events[3, i]
        for k in ORDERS:
            a = p["arms"]["links_"+k]["masks"]
            b = p["arms"]["links_"+k+"_four"]["masks"]
            assert all(x & y == x for x, y in zip(a, b, strict=True))
    for name, row in data["pooled"].items():
        repeat = 4 if name.endswith("_four") else 1
        points = []
        for p in panels:
            result = p["arms"][name]
            masks = result["masks"]
            assert len(masks) == 24 and all(0 <= x < 65536 for x in masks)
            hits = sum(x.bit_count() for x in masks)
            assert hits <= result["work"][0] <= hits*repeat
            assert result["false_accepts"] == 0
            budget(result["work"], 24*16*repeat, p["side"])
            assert len(bytes.fromhex(result["word_digest"])) == 32
            x = rates(masks)
            np.testing.assert_allclose(x.mean(0), result["rates"], atol=1.e-14, rtol=0)
            points.append(x)
        scores[name] = x = np.stack(points)
        np.testing.assert_allclose(x.mean((0, 1)), row["rates"], atol=1.e-14, rtol=0)
        stars = np.where(x.mean(1) >= .5, np.arange(136, 165, 4)[:, None], 0).max(0)
        assert stars.tolist() == row["star"]
        for field in ("tests", "work", "test_s", "walk_s", "replay_s", "false_accepts"):
            assert np.array_equal(sum(np.array(p["arms"][name][field]) for p in panels), row[field])
    return scores


def paired(a, b):
    """Equal weight per level. Boards within levels are the sampling units."""
    x = (a-b)*100
    levels, boards = x.shape[:2]
    return x.mean((0, 1)), np.sqrt(x.var(axis=1, ddof=1).sum(0)/boards)/levels


def report(data):
    scores = check(data)
    print("build, fit, panel seconds", *(round(data[k], 2) for k in ("build_s", "train_s", "exam_s")))
    for k in ORDERS:
        for name in [p+"_"+k for p in PROOFS]+["links_"+k+"_four"]:
            s = data["pooled"][name]
            print(name, np.round(100*scores[name].mean((0, 1)), 3), s["star"],
                  *s["work"][:2], round(s["test_s"]+s["walk_s"], 2))
            if name != "path_"+k:
                delta, se = paired(scores["path_"+k], scores[name])
                print("  path minus arm (points), SE", delta.round(3), se.round(3))
    print("events", {k: sum(sum(p["events"][k]) for p in data["panels"]) for k in PROOFS})
    log = [p["refinement"]["path"] for p in data["panels"]]
    print("unfinished", sum(np.count_nonzero(r["changed"]) for r in log))
    print("sweep quantiles", np.percentile([s for r in log for s in r["steps"]], [0, 50, 90, 100]))
    print("proof seconds", {k: round(sum(p["proof_s"][k] for p in data["panels"]), 2) for k in PROOFS})
    print("successes", sum(row["work"][0] for row in data["pooled"].values()))


if __name__ == "__main__":
    report(json.loads((HERE/"shuttle-corridor-9381.json").read_text()))
