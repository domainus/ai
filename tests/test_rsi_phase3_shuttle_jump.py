from functools import cache
from itertools import permutations

import numpy as np
import pytest

from research.llm_rsi.phase3 import shuttle as m, shuttle_table as tab
from research.llm_rsi.phase3.shuttle_jump import Guide
from research.llm_rsi.phase3.shuttle_message import Factor


def test_small_search_and_trace():
    g = m.Grid(3, 2)
    good, _, _ = g.census()
    for s in permutations(g.home):
        if s == g.home:
            continue
        t = tab.prepare(tab.compile_task(g, s), 3)
        if t.rejected:
            assert s not in good
            continue
        for kind in ("rank", "both"):
            row = Guide(t, 3, kind).run([59, 62], 200, record=True)
            assert np.all(row.stats[:, 0] == (1 if s in good else -1))
            if s in good:
                assert all(g.verify(s, word) for word in row.paths)
                assert np.all(row.trace[:, :, 6].sum(1) == g.budget(s))


def test_joint_output_certificate_and_projected_conflict():
    g = m.Grid(4, 2)
    good, _, _ = g.census()
    board = (2, 7, 4, 5, 1, 6, 3, 0)
    assert m.swapped(board, (2, 6)) not in good
    t = tab.prepare(tab.compile_task(g, board), 3)
    aim = [tuple(t.task.facts[[a, b], 1]) == (2, 6) and
           tuple(t.task.facts[[a, b], 0]) == (2, 6) for a, b, _, _ in t.ops]
    assert sum(aim) == 1
    solver = Guide(t, 4)
    for joint in (False, True):
        row = solver.run([23], 1, np.array(aim)*100., joint=joint, record=True)
        assert row.trace[0, aim, 1].item() == int(not joint)
    board = (6, 7, 5, 4, 2, 3, 1, 0)
    t = tab.prepare(tab.compile_task(g, board), 3)
    solver = Guide(t, 4)
    row = solver.run(range(32), 400, record=True)
    assert np.all(row.stats[:, 0] == 1)
    assert np.any(row.leaf < 0)
    for leaf in row.leaf[row.stats[:, 6] > 0]:
        pos, out = list(g.home), list(board)
        for choice in leaf[leaf > 0]:
            a, b, _, _ = t.ops[choice-1]
            i, u = t.task.facts[a]
            j, v = t.task.facts[b]
            assert (i, j) == (pos[u], pos[v])
            pos[u], pos[v] = pos[v], pos[u]
            out[u], out[v] = out[v], out[u]
        assert tuple(out) not in good
    with pytest.raises(ValueError):
        solver.run([1], 2, np.nan)


@pytest.mark.parametrize("board,key,expected", [
    ((7, 6, 8, 5, 10, 3, 9, 1, 2, 0, 4, 11), 5, True),
    ((9, 8, 7, 6, 3, 0, 4, 10, 11, 2, 5, 1), 0, False),
])
def test_skip_open_fork_against_all_reducing_swaps(board, key, expected):
    g = m.Grid(4, 3)

    @cache
    def wins(s):
        return s == g.home or any(wins(m.swapped(s, move)) for move in g.moves(s))

    assert wins(board) is expected
    solver = Guide(tab.prepare(tab.compile_task(g, board), 3), 4)
    walked = solver.run([key], 2000, record=True)
    status, *_, skipped, crossed, checked = walked.stats[0]
    assert skipped > 0 and crossed >= skipped and checked > walked.stats[0, 6]
    assert status == (1 if expected else -1)
    if expected:
        assert g.verify(board, walked.paths[0])


def test_messages_against_path_enumeration():
    g = m.Grid(4, 2)
    s = (6, 7, 5, 4, 2, 3, 1, 0)
    graph = Factor.build(tab.prepare(tab.compile_task(g, s), 3), 4)

    @cache
    def paths(a):
        if a in graph.last:
            return [()]
        return [(i,) + p for i in np.flatnonzero(graph.a == a) for p in paths(graph.c[i])]

    for message in (np.zeros(len(graph.a)), np.random.default_rng(7).normal(size=len(graph.a))):
        incoming = np.exp(message[graph.indices ^ 1])
        got = graph.pass_once(message)
        for i in graph.first:
            routes = paths(i)
            weights = np.array([np.prod([incoming[e] for e in p]) for p in routes])
            for e in {e for p in routes for e in p}:
                through = np.array([e in p for p in routes])
                expected = 10. if through.all() else np.clip(
                    np.log(weights[through].sum()/incoming[e]/weights[~through].sum()), -10., 10.)
                assert got[e] == pytest.approx(expected)
