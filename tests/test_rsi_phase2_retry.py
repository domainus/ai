from fractions import Fraction
from itertools import permutations
from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase2 import retry


def test_saturated_retry_is_not_a_tie():
    large = retry.retry(128, [41], 64)
    assert float(large) == 1. and large < 1
    assert large == 1-Fraction(comb(87, 64), comb(128, 64))
    assert retry.retry(128, [65], 64) == 1
    assert retry.retry(4, [1, 2, 3], 2) == Fraction(7, 9)
    for bad in ([1, -1], [False], [1.2], [7], []):
        with pytest.raises(ValueError):
            retry.retry(5, bad, 2)


def test_search_preserves_ties_and_falls_back_without_truth():
    valid = np.array([[0, 1, 1, 0, 0]], bool)
    pass_bit = np.array([[0, 0, 0, 1, 0]], bool)
    scores = np.array([[2., 1., 2., 0., 0.]])
    for row in permutations(range(5)):
        first, second = row[:2], row[2:4]
        ranked, guarded, accepted, perfect = retry.winners(
            np.array([row]), 2, scores, pass_bit, valid)
        for j, pair in enumerate((first, second)):
            assert ranked[0, j] == max(pair, key=lambda i: scores[0, i])
            assert guarded[0, j] == next((i for i in pair if pass_bit[0, i]), pair[0])
            assert accepted[0, j] == (3 in pair)
            assert perfect[0, j] == any(valid[0, i] for i in pair)
        changed = retry.winners(np.array([row]), 2, scores, pass_bit, ~valid)
        for i, original in enumerate((ranked, guarded, accepted)):
            np.testing.assert_array_equal(changed[i], original)


def test_every_service_and_exact_cost(monkeypatch):
    # Preserve the exact integer ratio while exercising the full registered widths.
    monkeypatch.setattr(retry.d, "HOLDOUT", 3)
    monkeypatch.setattr(retry.d, "SUPERVISED", 256)
    flags = np.zeros((3, 1408), bool)
    flags[2] = True
    raw, summaries, evidence = retry.services(901, flags.astype(float), ~flags, flags)
    assert len(raw) == 15 and len(summaries) == len(evidence) == 20
    assert [summaries[f"g5_k{k}"]["width"] for k in (1, 4, 16, 64)] == [641, 161, 41, 11]
    assert [summaries[f"g5_k{k}"]["groups"] for k in (1, 4, 16, 64)] == [2, 8, 34, 128]
    for values in raw.values():
        assert all(rate == Fraction(1, 3) for rate in values.values())
