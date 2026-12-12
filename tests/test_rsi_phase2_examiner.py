from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest

from research.llm_rsi.phase2 import examiner, public


def test_public_units_and_exact_alternative_interpreters():
    stream = np.random.default_rng(742)
    for i in range(3, 9):
        for n in (0, 1):
            x, z = public.worked(stream, 500, i, n)
            choices = np.broadcast_to(z[:, None, :], (len(x), 7, 15)).astype(np.uint8).copy()
            choices[:, 1, 1] = choices[:, 1, 0]
            choices[:, 2, 2*i-2] = 11
            choices[:, 3, 2*i-2] = 9
            choices[:, 4, 2*i-2] = 10
            choices[:, 5, 2*i-2] = 8
            choices[:, 6] = stream.integers(0, 15, (len(x), 15))
            labels = examiner.integer_stack(x, choices)
            assert (labels[:, 0] == 0).all() and (labels[:, 1] == 3).all()
            np.testing.assert_array_equal(labels, examiner.reference(x, choices))
            np.testing.assert_array_equal(labels.ravel(), public.grade(
                np.repeat(x, 7, axis=0), choices.reshape(-1, 15)))
            with pytest.raises(ValueError):
                examiner.reference(x, choices.astype(float))


def all_results(cards):
    if len(cards) == 1:
        yield Fraction(cards[0]), 0
        return
    for i in range(1, len(cards)):
        for a, x in all_results(cards[:i]):
            for b, y in all_results(cards[i:]):
                for c in (a+b, a-b, a*b, a/b):
                    if c.denominator == 1 and c > 0:
                        yield c, 1+max(x, y)


def test_counts_include_both_orders_of_equal_subtree_values():
    for cards in ((1, 2, 3), (1, 2, 5, 6), (2, 3, 4, 8), (1, 4, 6, 12)):
        catalog = {}
        for order in permutations(cards):
            for value, depth in all_results(order):
                catalog.setdefault(int(value), []).append(depth)
        for value, depths in catalog.items():
            assert examiner.solve([value, *cards]) == (len(depths), min(depths))
        assert examiner.solve([max(catalog)+1, *cards]) == (0, None)
    assert examiner.total_programs(4) == 24*5*64
    assert [len(list(examiner.splits((1 << n)-1))) for n in range(1, 9)] == [
        0, 1, 3, 7, 15, 31, 63, 127]


def test_public_ladder_fixture_is_deterministic_and_every_target_reachable():
    def draw():
        return examiner.problems(np.random.default_rng(1102), (4, 5, 6, 7, 8), 2, 1)
    x = draw()
    np.testing.assert_array_equal(x, draw())
    assert len(np.unique(public.key(x))) == 10
    assert len(examiner.describe(x)) == 10
