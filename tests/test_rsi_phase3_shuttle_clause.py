from itertools import permutations
from random import Random

import numpy as np
import pytest

from research.llm_rsi.phase3 import shuttle as m
from research.llm_rsi.phase3 import shuttle_clause as c
from research.llm_rsi.phase3 import shuttle_split as p
from research.llm_rsi.phase3 import shuttle_table as t


def test_packed_layout_and_borrows():
    dense = list(range(64))
    groups = [dense, [0], [5, 4], list(range(61)), [2, 3], [4]]
    a = t.pack(64, groups)
    assert a.shape == (3, 64)
    assert a[0, 63] == ~63 and a[1, 0] == ~0 and a[2, 2] == ~4
    assert np.all(a[2, 3:] == np.iinfo(np.int32).min)
    for group in [[], dense+[0], [-1], [64]]:
        with pytest.raises(ValueError):
            t.pack(64, [group])
    rng = Random(467)
    for _ in range(500):
        cuts = sorted({0, 64, *rng.choices(range(64), k=rng.randrange(64))})
        low = sum(1 << i for i in cuts[:-1])
        high = sum(1 << (i-1) for i in cuts[1:])
        z = rng.getrandbits(64)
        full = ((z | high) - low) | z
        for i, j in zip(cuts, cuts[1:]):
            assert bool(full & 1 << (j-1)) == bool((z >> i) & ((1 << (j-i))-1))


def test_exhaustive_small_successors_and_all_splits():
    g = m.Grid(3, 2)
    good, _, _ = g.census()
    for s in permutations(g.home):
        if s == g.home:
            continue
        task = t.compile_task(g, s)
        table = t.prepare(task, 3)
        for level in (5, 6):
            coupled = t.prepare(task, level)
            if s in good:
                assert not coupled.rejected
                assert coupled.solve([145], 1000, c.groups(coupled, 3))[0][0, 0] == 1
        if table.rejected:
            assert s not in good
            continue
        menu = p.Pivots(table, 3)
        for candidate in [table] + [menu.probe(j) for j in range(len(menu.menu))]:
            if candidate.rejected:
                assert s not in good
                continue
            for kind in ("rank", "axis", "both"):
                groups = c.clauses(candidate, 3, kind)
                if kind != "both":
                    assert len(groups) == 2 * g.budget(s)
                    assert sorted(i for row in groups for i in row) == sorted(list(range(len(candidate.ops)))*2)
                stats, words = candidate.solve([773], 1000, groups)
                assert stats[0, 0] == (1 if s in good else -1)
                if s in good:
                    assert g.verify(s, words[0])


def test_sparse_events_and_case_partition():
    s = (9, 15, 7, 14, 13, 12, 2, 10, 0, 4, 1, 5, 6, 11, 3, 8)
    g = m.Grid(4, 4)
    table = t.prepare(t.compile_task(g, s), 4)
    pivots = p.Pivots(table, 4)
    j = pivots.menu.tolist().index([7, 1, 1])
    assert pivots.probe(j).rejected
    rng = Random(9360)
    g = m.Grid(7, 7)
    for s in g.sample(rng, 73, 5)[0]:
        table = t.prepare(t.compile_task(g, s), 3)
        for _ in range(4):
            pivots = p.Pivots(table, 7)
            idx = rng.randrange(len(pivots.menu))
            newer = pivots.probe(idx)
            assert not newer.rejected and len(newer.ops) <= len(table.ops)
            assert np.all(newer.rows | table.rows == table.rows)
            groups = c.clauses(newer, 7, "both")
            stats, paths = newer.solve(np.arange(8), 146, groups)
            assert stats[:, 0].min() >= 0
            for word in paths[stats[:, 0] == 1]:
                assert g.verify(s, word)
            table = newer
