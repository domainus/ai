"""Small exhaustive checks for the post-hoc Trial 1 comparisons."""

from itertools import combinations_with_replacement, permutations, product
from math import factorial

import numpy as np
import pytest

from research.llm_rsi.phase2.trial1.contrast_audit import retry, triple


def test_three_votes_across_distinct_draws():
    for m in (3, 4, 5):
        rows = np.array(list(combinations_with_replacement(range(8), m)))
        h = np.stack([np.bincount(row, minlength=8) for row in rows]).astype(np.uint8)
        actual = triple(h)
        for got, indices in zip(actual, ([(i, i, i) for i in range(m)],
                                         product(range(m), repeat=3),
                                         permutations(range(m), 3)), strict=True):
            hits = [((rows[:, i] & 1) + (rows[:, j] & 2) + (rows[:, k] & 4)) == 7
                    for i, j, k in indices]
            np.testing.assert_array_equal(got, np.mean(hits, axis=0))


def test_invalid_triple_denominator():
    with pytest.raises(ValueError):
        triple(np.array([[2, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int64))


def test_first_of_each_scored_group():
    for n, width, k in ((5, 2, 2), (6, 2, 3), (7, 3, 2)):
        for c in range(n+1):
            total = sum(any(perm[j*width] < c for j in range(k))
                        for perm in permutations(range(n)))
            assert total == factorial(n) * retry(n, k, np.array([c]))
