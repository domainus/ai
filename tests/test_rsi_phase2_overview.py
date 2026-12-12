"""Only invented masks and score curves."""

import numpy as np
import pytest

from research.llm_rsi.phase2 import overview as o


def test_average_of_ratios_distinct_from_ratio_of_totals():
    a = np.array([[1, 0, 0], [1, 1, 1]], bool)
    b = np.array([[0, 1, 1], [1, 1, 1]], bool)
    assert o.changes(a, b) == dict(retained=3, eligible=4, lost=1, gained=2, defined=2, mean=.5)
    assert o.changes(~a, b)["mean"] is None
    x = o.confusion(2, 1, 4, 3)
    assert x["false_positive"] == .25 and x["false_negative"] == 2/3 and x["false_discovery"] == 1/3
    assert o.confusion(0, 0, 80, 21)["false_discovery"] is None


def test_certificate_and_ranking_are_descriptive():
    flags = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 1], [1, 1, 1, 1]], bool)
    assert o.certificate(flags) == dict(available=3, positive=2, missing=1, above=1, possible=3,
                                       straddling=1)
    flags[0, 3] = True
    with pytest.raises(ValueError):
        o.certificate(flags)
    row = np.array([[[.2, .1], [.3, .1-1e-15], [.3, .15], [.4, .13],
                     [.45, .2], [.5, .18], [.55, .17]]])
    assert o.ranking(row)["first_decline"] == [4, 8]
    assert o.crossing([.10]*7) == ">64"
    assert o.crossing([0, 0, 0, .11, .2, .2, .2]) == 8


def test_coverage_and_retry_keep_empty_cells():
    c = np.array([[0, 1, 128]], int)
    r = o.performance(c, c > 0)
    assert r["greedy"] == 2/3 and r["coverage"] == 1/3
    for k in (1, 4, 16, 64):
        assert r[f"pass{k}"] == (1+k/128)/3
    assert o.dependence(np.zeros((16, 8), int))["mean_seed_pearson"] is None
