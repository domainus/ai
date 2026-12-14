from functools import cache
import numpy as np
import pytest

from research.llm_rsi.phase3 import shuttle as sh, shuttle_cover as cv
from research.llm_rsi.phase3 import shuttle_cover_check as check
from research.llm_rsi.phase3 import shuttle_order as so, shuttle_table as st


def test_cover_and_support_census():
    r = check.census(3)
    assert (r["total"], r["feasible"], r["words"]) == (720, 376, 7124)
    assert r["solves"] >= 750


NO = (9, 15, 7, 14, 13, 12, 2, 10, 0, 4, 1, 5, 6, 11, 3, 8)
YES = (6, 2, 4, 9, 14, 11, 12, 1, 3, 0, 15, 7, 13, 10, 8, 5)


def possible(g, board):
    @cache
    def reach(s):
        return s == g.home or any(reach(sh.swapped(s, m)) for m in g.moves(s))

    return reach(board)


def unclosed(g, b):
    return cv.Cover(so.prove(st.prepare(st.compile_task(g, b), 3), 4, limit=0))


@pytest.mark.parametrize("board", [NO, YES])
def test_jumps_over_unused_choices_match_literal_search(board):
    g = sh.Grid(4, 4)
    truth = possible(g, board)
    job = unclosed(g, board)
    for axis in (False, True):
        r = job.run(range(32), 100000, axis=axis)
        assert (r.stats[:, 0] == (1 if truth else -1)).all()
        assert r.stats[:, 4].sum() > 0 and r.stats[:, 6].sum() > 0
        if truth:
            assert all(g.verify(board, p.tolist()) for p in r.paths)
    for mode in ("leaf", "cycle"):
        r = job.run([0, 1], 100000, mode=mode)
        assert (r.stats[:, 0] == (1 if truth else -1)).all()
        assert not r.stats[:, 4].any()


def test_disjoint_choices_can_be_skipped_without_proving_a_false_win():
    # Distances forbid crossing the central boundary. The upper half is impossible.
    g = sh.Grid(4, 8)
    job = unclosed(g, NO+tuple(a+16 for a in YES))
    r = job.run(range(32), 100000)
    assert np.all(r.stats[:, 0] == -1)
    assert r.stats[:, 4].sum() >= 32
    timeout = job.run(range(3), 1)
    assert not timeout.stats[:, 0].any()
    assert np.all(timeout.stats[:, 1] == 1)
    assert np.all(timeout.paths == -1)


def test_multiple_words_of_choices_and_conflict_bits():
    g = sh.Grid(4, 16)
    board = tuple(a+16*i for i in range(4) for a in YES)
    job = unclosed(g, board)
    assert job.rows.shape[1] > 1 and job.table.task.steps > 64
    for axis in (True, False):
        r = job.run(range(12), 100000, gain=.3, axis=axis)
        assert np.all(r.stats[:, 0] == 1)
        assert all(g.verify(board, p.tolist()) for p in r.paths)
        assert r.stats[:, 4].sum() > 0
