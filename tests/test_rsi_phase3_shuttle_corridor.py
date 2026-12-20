"""Independent route replay and uncompressed path checks for 54K."""
from functools import cache
import json
from random import Random

import numpy as np
import pytest

from research.llm_rsi.phase3 import shuttle as sh, shuttle_corridor as cc
from research.llm_rsi.phase3 import shuttle_corridor_result as result
from research.llm_rsi.phase3 import shuttle_order as so, shuttle_table as st
from research.llm_rsi.phase3.shuttle_cover import Cover


def literal_count(grid, board):
    @cache
    def count(b):
        if b == grid.home:
            return 1
        return sum(count(sh.swapped(b, move)) for move in grid.moves(b))

    return count(board)


def support(tab, matrix, k):
    """Enumerate one token's paths and both cuts in each complete path."""
    arcs = [[] for _ in tab.task.facts]
    for event, (a, b, c, d) in enumerate(tab.ops):
        if matrix[event, event]:
            arcs[a].append((event, c))
            arcs[b].append((event, d))

    def paths(u):
        if u == tab.task.last[k]:
            yield []
        for event, v in arcs[u]:
            for suffix in paths(v):
                yield [event]+suffix

    result = np.zeros_like(matrix)
    for path in paths(tab.task.first[k]):
        allowed = []
        for cut in range(len(path)+1):
            allowed.append(matrix[path[:cut]].all(0) & matrix[:, path[cut:]].all(1))
        for i, x in enumerate(allowed):
            for y in allowed[i:]:
                result |= x[:, None] & y[None]
    return result


def test_joining_steps_can_remove_an_order_even_when_all_ranks_pass():
    g = sh.Grid(4, 2)
    board = (1, 3, 4, 5, 6, 2, 7, 0)
    tab = st.prepare(st.compile_task(g, board), 3)
    all_ranks = so.prove(tab, 4, all_ranks=True)
    assert all_ranks.unpack().sum() == 217
    path, steps = cc.refine(all_ranks)
    assert steps[:, 3].tolist() == [1, 0]
    assert np.argwhere(all_ranks.unpack() & ~path.unpack()).tolist() == [[18, 2]]
    assert literal_count(g, board) == 780
    for k in range(8):
        expected = all_ranks.unpack() & support(tab, all_ranks.unpack(), k)
        actual, _ = cc.refine(all_ranks, [k], limit=1)
        np.testing.assert_array_equal(expected, actual.unpack())
        assert bool(expected[18, 2]) == (k != 5)


def test_path_refutation_agrees_with_literal_dfs():
    g = sh.Grid(4, 4)
    board = (14, 10, 4, 13, 11, 3, 8, 9, 6, 7, 12, 1, 2, 5, 0, 15)
    tab = st.prepare(st.compile_task(g, board), 3)
    both = cc.rank_axis(tab, 4)
    assert len(both.keep) == 243 and not both.table.rejected
    path, history = cc.refine(so.prove(tab, 4))
    assert path.table.rejected and not len(path.keep)
    assert history[:, 3].sum() == 39898 and len(history) == 46
    assert literal_count(g, board) == 0


def test_boundary_clauses_can_still_require_a_backwards_path():
    g = sh.Grid(4, 4)
    board = (10, 11, 12, 8, 5, 0, 2, 9, 7, 13, 3, 4, 6, 14, 15, 1)
    tab = st.prepare(st.compile_task(g, board), 3)
    both = cc.rank_axis(tab, 4)
    path, _ = cc.refine(so.prove(tab, 4))
    assert both.unpack().sum() == 3231
    assert np.argwhere(both.unpack() & ~path.unpack()).tolist() == [[19, 114]]
    possible = support(tab, both.unpack(), 8)
    np.testing.assert_array_equal(both.unpack() & possible, path.unpack())
    assert literal_count(g, board) == 127583399627


def test_numpy_width_uses_exact_same_layer_order():
    g = sh.Grid(4, 2)
    board = (3, 4, 5, 6, 7, 0, 1, 2)
    tab = st.prepare(st.compile_task(g, board), 3)
    regular, _ = cc.refine(so.prove(tab, 4))
    numpy_width, _ = cc.refine(so.prove(tab, np.int64(4)))
    assert literal_count(g, board) > 0 and len(regular.keep) == 18
    np.testing.assert_array_equal(regular.relation, numpy_width.relation)


def test_changed_pivots_equal_fresh_sweeps_in_both_directions():
    g = sh.Grid(7, 7)
    for board in g.sample(Random(9379), 78, 5)[0]:
        t = st.prepare(st.compile_task(g, board), 3)
        order = so.prove(t, 7)
        assert len(order.keep) > 64
        k = len(t.task.first)
        with pytest.raises(ValueError):
            cc.refine(order, [k])
        for subset in (range(k), range(1, k, 3)):
            at_once, history = cc.refine(order, subset)
            step = order
            for lost in history[:, 3]:
                step, work = cc.refine(step, list(reversed(subset)), limit=1)
                assert work[0, 3] == lost
            assert lost == 0
            np.testing.assert_array_equal(step.relation, at_once.relation)
        full, _ = cc.refine(order)
        assert not np.any(full.unpack() & ~so.prove(t, 7, all_ranks=True).unpack())
        run = Cover(full).run(np.arange(4), 5000)
        assert np.all(run.stats[:, 0] == 1)
        assert all(g.verify(board, path.tolist()) for path in run.paths)


def test_public_recount_detects_a_moved_restart_even_if_counts_match():
    data = json.loads((result.HERE/"shuttle-corridor-9381.json").read_text())
    scores = result.check(data)
    assert scores["path_deep"].shape == (8, 24, 3)
    panel = data["panels"][-1]["arms"]
    four = panel["links_deep_four"]["masks"]
    i = next(i for i, m in enumerate(panel["links_deep"]["masks"])
             if m and four[i] != 65535)
    m = panel["links_deep"]["masks"][i]
    free = 65535 ^ four[i]
    four[i] ^= (m & -m) | (free & -free)
    with pytest.raises(AssertionError):
        result.check(data)
