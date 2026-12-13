from itertools import permutations
from math import factorial
from random import Random

from research.llm_rsi.phase3 import schedule as s
from research.llm_rsi.phase3.calibration import code_bound
from research.llm_rsi.phase3.profile_bound import bisect_cells, fixed_cells, leaf_depths


def test_all_small_profiles_and_exact_conditioning():
    for n in range(2, 7):
        limit = sum(j.bit_length() for j in range(n))
        profiles = list(permutations(range(1, n+1)))
        for strategy in ("fixed", "bisect"):
            for budget in (max(0, limit-2), limit):
                cells = {}
                for profile in profiles:
                    replies = tuple(s.calibrate(profile, budget, strategy))
                    assert len(replies) == budget
                    cells.setdefault(replies, set()).add(profile)
                assert len(cells) <= (code_bound(n, budget) if strategy == "fixed" else 2**budget)
                assert len(cells) == (fixed_cells if strategy == "fixed" else bisect_cells)(n, budget)
                for replies, compatible in cells.items():
                    size, decode = s.matching(n, replies)
                    assert size == len(compatible)
                    assert {decode(j) for j in range(size)} == compatible
                    if strategy == "bisect" and budget == limit:
                        assert size == 1
    assert code_bound(12, 33) == 7077888 < .0148*factorial(12)
    assert sum(i.bit_length() for i in range(12)) == 33
    assert sum(leaf_depths(12).values()) == factorial(12)
    assert bisect_cells(12, 29) == 336182272
    assert fixed_cells(12, 33) == 789600


def test_slack_equality_and_bad_witnesses():
    types = tuple(range(12))*3
    dag = s.Block(types, ())
    a, b = tuple(range(1, 13)), (2, 1)+tuple(range(3, 13))
    steps = [max(x, y) for x, y in zip(a, b)]
    plans = [[(79*j+sum(steps[:i]), w) for w in range(3) for i in range(12)]
             for j in range(5)]
    for d in (a, b):
        assert s.check([dag]*4, plans[:4], d)
        assert not s.check([dag]*5, plans, d)
    assert not s.check([s.Block(types, ((12, 0),))], plans[:1], a)
    assert not s.check([dag], [[]], a)
    assert not s.check([dag]*2, plans[:1]*2, a)
    for wrong in ((0, 3), (-1, 0), (0, 1), (0, False)):
        bad = plans[0].copy()
        bad[0] = wrong
        assert not s.check([dag], [bad], a)


def test_list_solver_has_an_independent_checker():
    for k in range(15):
        task = s.graph(k, k % 5+1)
        assert all(sorted(b.types) == sorted(tuple(range(12))*3) for b in task)
        prepared = [s.Ready(b) for b in task]
        d = tuple(Random(k).sample(s.RUNTIME, s.TYPES))
        length, plan = s.schedule(prepared, d, k)
        assert s.check(task, plan, d) == (length <= s.deadline(len(task)))
        assert max(plan[-1][i][0]+d[t] for i, t in enumerate(task[-1].types)) == length
        assert s.schedule(prepared, d, k) == (length, plan)
