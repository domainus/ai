import subprocess
import sys

import numpy as np

from research.llm_rsi.phase2 import training_truth


def test_public_assessment_entry_point():
    help_text = subprocess.check_output(
        [sys.executable, "-B", "-m", training_truth.__name__, "--help"], text=True)
    assert "root" in help_text and "3101" in help_text


def test_teaching_denominator_and_fallback():
    labels = np.array([[1, 0], [0, 3], [2, 1]])
    scores = np.array([[[.9]*3, [.1]*3], [[.1]*3, [.6]*3], [[.6]*3, [.8]*3]])
    winners = np.array([0, -1, 1])
    yes = scores[:, :, 0] >= .70
    t = training_truth.groups(labels, scores, winners, yes, np.full(3, True))
    assert (t["correct"], t["wrong"], t["returned"], t["passed"]) == (0, 2, 1, 2)
    assert t["precision"] == 0 and t["raw_guard"] == dict(tp=0, fp=2, fn=2, tn=2)
    empty = training_truth.groups(labels, scores, winners, yes, np.full(3, False))
    assert empty["precision"] is None and empty["mean_score"] is None


def test_forged_selection_labels_and_replication_are_rejected(monkeypatch):
    import pytest
    from research.llm_rsi.phase2 import design, loop, public, teaching_audit
    from research.llm_rsi.phase2.runtime import rng

    monkeypatch.setattr(design, "GROUPS", 12)
    monkeypatch.setattr(design, "HISTORY", 1012)
    x, z = public.problems(rng("fixture public"), 12, role="query")
    bank = public.problems(rng("fixture anchors"), design.ANCHORS, role="anchor")
    row = dict(queries=x, hot=np.arange(len(x)) < 6, z=np.repeat(z.astype(np.uint8), 8, 0),
               logits=rng("logits").normal(size=(96, 3, 4)), coin=np.zeros(96, np.int8))
    for arm in ("early", "perfect", "rank"):
        truth = np.ones(96, bool) if arm == "perfect" else None
        row["winner"] = loop.choose(arm, row["logits"], row["coin"], truth)
        target = loop.curriculum(arm, 2904, 1, bank, [], loop.accepted(row))
        correct, counts = teaching_audit.inspect(row, target, arm, 1)
        direct, results = training_truth.review(row)
        np.testing.assert_array_equal(correct, direct)
        assert counts["all"][2] == results["all"]["correct"]
        for name, entry in results.items():
            assert counts[name][5:8] == tuple(entry[k] for k in ("candidates", "solvable", "returned"))
            assert counts[name][8:] == tuple(entry["raw_guard"][k] for k in ("tp", "fp", "fn", "tn"))
        fake = row["winner"].copy()
        fake[0] = (fake[0]+1) % 8
        with pytest.raises(ValueError, match="winner"):
            teaching_audit.inspect(dict(row, winner=fake), target, arm, 1)
        chosen = np.flatnonzero(target["source"] > 0)
        if len(chosen):
            target["z"][chosen[0], 0] = 17
            with pytest.raises(ValueError, match="content"):
                teaching_audit.inspect(row, target, arm, 1)
