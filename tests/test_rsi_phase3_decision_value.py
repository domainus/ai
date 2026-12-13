import numpy as np

from research.llm_rsi.phase3.decision_value import frontier


def test_exact_value_of_choosing_the_second_question():
    outcomes = np.arange(4)
    binary = outcomes[:, None] < np.array([1, 2, 3])
    gain = np.eye(4, dtype=int)
    report = frontier(binary, gain, 3)
    assert [(a["fixed"], a["adaptive"]) for a in report] == [(1, 1), (2, 2), (3, 4), (4, 4)]
    assert report[2]["tree"] == [1, [2, 3, 2], [0, 1, 0]]


def test_stop_when_indistinguishable():
    tied = np.zeros((4, 3), bool)
    data = frontier(tied, np.eye(4, dtype=int), 3)
    assert all(r["fixed"] == r["adaptive"] == 1 for r in data)
