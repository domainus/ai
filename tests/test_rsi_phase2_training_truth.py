import numpy as np

from research.llm_rsi.phase2 import training_truth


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
