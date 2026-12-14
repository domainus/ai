from fractions import Fraction as Q
from itertools import combinations
from math import lcm

import numpy as np
import pytest

from research.llm_rsi.phase3 import locate as loc


def test_sharp_game_for_every_small_cut_quota():
    for size in range(1, 13):
        for k in range(size):
            game = (k,)
            v = loc.minimax(size, game)
            a = loc.schedule(size, game)
            assert a.shape[1] == k and np.all(np.diff(a, axis=1) > 0)
            wins = loc.isolated(size, a).sum(0)
            assert Q(int(min(wins)), len(a)) == v
            p = loc.adversary(size, game)
            assert sum(p) == 1 and min(p) >= 0
            menus = np.array(list(combinations(range(1, size), k)), int)
            success = loc.isolated(size, menus)
            assert max(success.astype(int) @ np.array(p, object)) == v


def test_batched_policy_matches_exhaustive_weighted_optimum():
    rng = np.random.default_rng(920)
    for n in range(2, 12):
        w = rng.integers(0, 6, (12, n))
        for batches in [(), (1,), (2,), (1, 1), (1, 2), (1, 1, 1)]:
            k = loc.budget(n, batches)
            menus = np.array(list(combinations(range(1, n), k)), int)
            value = (loc.isolated(n, menus) @ w.T).max(0)
            cuts = loc.best(w, batches)
            assert cuts.shape == (len(w), k) and np.all(np.diff(cuts, axis=1) > 0)
            assert np.array_equal((loc.isolated(n, cuts)*w).sum(1), value)


def test_large_dual_prices_and_actionable_exponential_gap():
    for n in [19, 23, 32, 49, 64, 96]:
        for batches in [(1, 1, 1), (2, 2), (3, 1, 2), (1,)*5]:
            v = loc.minimax(n, batches)
            w = loc.adversary(n, batches)
            norm = lcm(*(p.denominator for p in w))
            weight = np.array([int(p*norm) for p in w])[None]
            assert np.all(weight >= 0) and weight.sum() == norm
            winner = loc.best(weight, batches)
            assert Q(int((loc.isolated(n, winner)*weight).sum()), norm) == v
            a = loc.schedule(n, batches)
            assert Q(int(loc.isolated(n, a).sum(0).min()), len(a)) == v
    assert loc.minimax(32, (3,)) == Q(1, 15)
    assert loc.minimax(32, (1, 1, 1)) == Q(1, 5)
    assert loc.minimax(32, (1,)*5) == 1
    assert loc.minimax(32, (5,)) == Q(3, 23)


def test_invalid_query_problems():
    for size, batches in [(1, [-1]), (0, ()), (5, (0.5,)), (2, [True])]:
        with pytest.raises(ValueError):
            loc.schedule(size, batches)
    for w in [[], [[1, -1]], [[0, np.nan]]]:
        with pytest.raises(ValueError):
            loc.best(w, [2])


def test_cut_weight_overflow_and_absorption():
    for big in [10**17, 10**480, 1.e308]:
        assert loc.best([[0, big, 1, 0, 0, 0]], [3]).tolist() == [[1, 2, 3]]
        assert loc.best([[0, big, big, big, 0, big, 0]], [4]).tolist() == [[1, 2, 3, 4]]
    assert loc.best([[0, Q(1, 3), Q(1, 10**90), 0, 0, 0]], [3]).tolist() == [[1, 2, 3]]


def test_adaptive_walk_recovers_exactly_the_planned_cell():
    for n in range(1, 39):
        for b in [(), (0, 2, 0, 1), (1, 1), (1, 1, 2), (2, 2, 1)]:
            for cuts in loc.schedule(n, b)[:3]:
                for e in range(1, n+1):
                    asked = []

                    def reply(q):
                        asked.append(q)
                        return [e > j for j in q]

                    lo, hi = loc.ask(n, cuts, b, reply)
                    assert lo == max([0, *(j for j in cuts if j < e)])+1
                    assert hi == min([n, *(j for j in cuts if j >= e)])
                    assert sum(map(len, asked)) <= sum(b)
    with pytest.raises(ValueError):
        loc.ask(5, [1, 3], [2], lambda q: [False, True])
