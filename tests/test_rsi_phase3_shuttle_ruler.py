"""Check conditional proofs against literal routes, and operator against direct fits."""
from functools import cache

import numpy as np
import pytest

from research.llm_rsi.phase3 import shuttle as sh, shuttle_cover as cv, shuttle_forks as f
from research.llm_rsi.phase3 import shuttle_order as so, shuttle_table as st
from research.llm_rsi.phase3 import shuttle_ruler as r, shuttle_ruler_trial as t


def possible(grid, job, required):
    table = job.agent.table
    pairs = {}
    for event in required:
        a, b = table.task.facts[table.ops[event, :2]]
        for (token, site), (partner, other) in ((a, b), (b, a)):
            goal = job.board[token]
            pairs[goal, grid.dist[site][goal]] = (site, job.board[partner], other)

    @cache
    def dfs(board):
        if board == grid.home:
            return True
        for i, j in grid.moves(board):
            a, b = board[i], board[j]
            left = pairs.get((a, grid.dist[i][a]))
            right = pairs.get((b, grid.dist[j][b]))
            if left in (None, (i, b, j)) and right in (None, (j, a, i)):
                if dfs(sh.swapped(board, (i, j))):
                    return True
        return False

    return dfs(job.board)


def test_chosen_pairs_never_refute_a_literal_continuation():
    # Track event IDs on the actual path for the exact checks below.
    grid = sh.Grid(4, 4)
    refuted = solved = 0
    for board, word in f.school.fresh(9375, 4, 20, 32):
        tab = st.prepare(st.compile_task(grid, board), 3)
        job = f.Task(board, cv.Cover(so.prove(tab, 4, limit=0)), None, None)
        known = job.mark(grid, word)
        with pytest.raises(ValueError):
            job.questions(grid, np.full_like(known, -1), 4)
        items, stats, _, prefix = job.questions(grid, known, 123)
        np.testing.assert_array_equal(np.sort(prefix), np.unique(known))
        for (d, left, other), flags in zip(items, stats, strict=True):
            assert left == prefix[d] and other not in known
            if flags[1, 0]:
                feasible = possible(grid, job, [*prefix[:d], other])
                assert feasible == (flags[1, 0] == 1)
                solved += feasible
                refuted += not feasible
    assert solved and refuted


def test_vectorized_ridge_matches_every_scalar_fit():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(200, 19))
    y = rng.normal(size=(200, 8))
    lab = r.Lab.fit(x, y)
    z = x/x.std(0)
    for rule in rng.normal(size=(7, 7)):
        rhs = np.r_[y[:, :7]@rule, np.zeros(19)]
        ref = np.linalg.lstsq(np.vstack([z, np.sqrt(.03*len(x))*np.eye(19)]), rhs,
                              rcond=None)[0]
        np.testing.assert_allclose(lab.pupil(rule), ref/x.std(0), atol=1.e-12)


def test_stopped_update_and_symmetric_experiment():
    rng = np.random.default_rng(2)
    x = r.unit(rng.normal(size=7))
    z = np.sqrt(7)*np.eye(7)
    jac = rng.normal(size=(7, 7))
    a = r.trial(x, z)
    y = 5+a@jac.T
    for g in (x, r.WIN):
        step, j = r.update(x, z, y, g, .2)
        np.testing.assert_allclose(j, jac, atol=1.e-12)
        u = jac.T@g
        want = r.unit(x+.2*r.unit(u-x*(x@u)))
        np.testing.assert_allclose(step, want)
        np.testing.assert_allclose(step, r.update(x, -z, y.reshape(7, 2, 7)[:, ::-1], g, .2)[0])
    np.testing.assert_array_equal(x, r.update(x, z, np.ones_like(y), x, .2)[0])


def test_growth_requires_record_and_frozen_grader_swaps():
    names = [*t.CONTROLS, "extra", *(n+k for n in t.TEMPS for k in ("_hard", "_soft")),
             *(p+str(i) for p in ("g", "ext", "lag") for i in range(7))]
    book = {n: dict(rates=[.2, .35, .4], star=[0, 0, 0], false_accepts=0) for n in names}
    for i in range(7):
        book[f"g{i}"]["rates"] = [.2+.05*i, .35+.04*i, .4+.04*i]
    book["g6"]["star"][0] = 136
    assert t.screen(book)["swaps"] and t.screen(book)["records"]
    book["ext5"] = book["g5"]
    assert not t.screen(book)["swaps"]
    book["g6"] = book["g3"]
    assert not t.screen(book)["records"]
