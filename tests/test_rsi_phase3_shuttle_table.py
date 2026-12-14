from itertools import permutations
from random import Random

import numpy as np
import pytest

from research.llm_rsi.phase3 import shuttle as m
from research.llm_rsi.phase3 import shuttle_proof as p
from research.llm_rsi.phase3 import shuttle_table as t


def test_small_instances_against_full_closure():
    grid = m.Grid(3, 2)
    good, _, _ = grid.census()
    for s in permutations(grid.home):
        if s == grid.home:
            continue
        task = t.compile_task(grid, s)
        for w in (1, 2, 3, 4):
            table = t.prepare(task, w)
            if w < 3:
                ops = p.narrow(p.events(grid, s), p.unary if w == 1 else p.pairs)
                assert table.rejected == (ops is None)
                if ops is not None:
                    assert [tuple(row) for row in table.ops] == ops
            if table.rejected:
                assert s not in good
                continue
            stats, words = table.solve([34], 1000)
            assert stats[0, 0] == (1 if s in good else -1)
            if s in good:
                assert grid.verify(s, words[0])


def test_persistent_support_and_split():
    g = m.Grid(4, 2)
    bad = (3, 6, 4, 5, 7, 2, 0, 1)
    task = t.compile_task(g, bad)
    assert not t.prepare(task, 2).rejected
    assert t.prepare(task, 3).rejected
    other = (9, 15, 7, 14, 13, 12, 2, 10, 0, 4, 1, 5, 6, 11, 3, 8)
    problem = p.events(m.Grid(4, 4), other)
    assert not t.prepare(t.compile_task(m.Grid(4, 4), other), 4).rejected
    facts, start, end, ops = problem
    for direction in (6, 11):
        restricted = [e for e in ops if all(facts[a] != (7, 7) or facts[b][1] == direction
                                             for a, b in zip(e[:2], e[2:]))]
        root = t.compile_task(m.Grid(4, 4), other)
        root.events = np.array(restricted, np.int32)
        assert t.prepare(root, 3).rejected


def test_board_spanning_multiple_machine_words():
    rng = Random(9360)
    g = m.Grid(6, 6)
    for s in g.sample(rng, 50, 4)[0]:
        task = t.compile_task(g, s)
        assert len(task.facts) > 128
        pairs = t.prepare(task, 2)
        assert [tuple(e) for e in pairs.ops] == p.narrow(p.events(g, s))
        for w in (0, 2, 3, 4):
            table = t.prepare(task, w)
            assert not table.rejected
            stats, words = table.solve(np.arange(8), 200)
            assert stats[:, 1].max() <= 200 and stats[:, 0].min() >= 0
            for word in words[stats[:, 0] == 1]:
                assert g.verify(s, word)


def test_invalid_permutations_and_bounds():
    g = m.Grid(2, 2)
    for s in [(0, 2, 2, 3), (0, 1, 2, -1), (1, 2, 3, 4), g.home]:
        with pytest.raises(ValueError):
            t.compile_task(g, s)
    table = t.prepare(t.compile_task(g, (1, 0, 2, 3)))
    with pytest.raises(ValueError):
        table.solve([1], 0)
