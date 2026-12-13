"""Read the one public pilot. No model, training, or task-generation call."""
from hashlib import sha256
import json

import numpy as np

from research.llm_rsi.phase3.domain import HERE
from research.llm_rsi.phase3.pilot import digest, measure
from research.llm_rsi.phase3.profile_trial import gate


def test_public_link_receipts():
    teacher, scores = [json.loads((HERE/f"link-{part}-7503.json").read_bytes())
                       for part in ("teachers", "scores")]
    assert digest(teacher) == scores["lock"]
    for k, w in teacher["registry"].items():
        assert sha256(np.array(w, dtype="<f8").tobytes()).hexdigest() == k
    assert len(teacher["draws"]) == 7
    assert all(len(t["raw"]) == 4 and t["unpadded"] <= 384 for t in teacher["draws"])
    summary, labels = scores["summary"], teacher["labels"]
    assert set(summary) == set(labels.values()) | {"known", "zero"}
    for k, r in summary.items():
        x = np.array(r["counts"])
        assert x.shape == (96, 6) and r["work"][0] == x.sum() and r["work"][1] <= 576*16*56
        assert measure(x, range(1, 7)) == r["passes"]
        steps = r["passes"]["1"]
        assert all(y >= .5 for y in steps["rung"][:steps["d"]])
        if k not in {"known", "zero"}:
            assert len(r["hits"]) == 576 and 0 <= min(r["hits"]) <= max(r["hits"]) <= 32
            assert r["accuracy"] == sum(r["hits"])/18432
    for phase, record in scores["gates"].items():
        prefix = phase+"/"
        assert gate(summary, {**labels, prefix+"local":"zero"}, prefix) == record
        assert not record["passed"]
    assert [sum(r[f"blind/G{i}"]["correct"] for r in teacher["reset"]) for i in range(7)] == [
        2050, 2297, 2319, 2367, 2540, 2656, 2701]
