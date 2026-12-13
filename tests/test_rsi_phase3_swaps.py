from random import Random

import numpy as np

from research.llm_rsi.phase3 import dispatch as ds, job_exchange as ex, schedule as s
from research.llm_rsi.phase3 import swap_panel as sp
from research.llm_rsi.phase3.domain import seed


def earliest(dag, d, a, b):
    edges = set(dag.edges)
    for worker in range(3):
        order = [b if i == a else a if i == b else i
                 for t, i in sorted((t, i) for i, (t, w) in enumerate(d.plan) if w == worker)]
        edges.update(zip(order, order[1:]))
    labels = [0]*s.JOBS
    for sweep in range(s.JOBS):
        previous = labels.copy()
        for u, v in edges:
            labels[v] = max(labels[v], previous[u]+d.times[u])
        if labels == previous:
            return labels
    return None


def test_swaps_are_earliest_or_infeasible_and_filter_is_sound():
    found = set()
    for k in range(30):
        profile = Random(k).sample(s.RUNTIME, s.TYPES)
        dag = s.block(seed(k))
        board = ex.Board.build(dag, profile, k)
        for d in board.drafts:
            start, worker = np.array(d.plan).T
            end = start+d.times
            load = np.bincount(worker, d.times)
            for i in np.flatnonzero(end == d.length):
                for j in np.flatnonzero((worker != worker[i]) & (np.asarray(d.times) < d.times[i])):
                    gap = d.times[i]-d.times[j]
                    revised = load.copy()
                    revised[worker[i]] -= gap
                    revised[worker[j]] += gap
                    assert ((board.drafts.index(d), i, j) in board.moves) == (revised.max() < board.best.length)
        for t, (m, i, j) in enumerate(board.moves[:5]):
            d = board.drafts[m]
            labels = earliest(dag, d, i, j)
            retimed = ex.retime(d, i, j)
            found.add(labels is None)
            if labels is None:
                assert retimed is None
            else:
                assert [p[0] for p in retimed[1]] == labels
                assert retimed[0] == max(a+b for a, b in zip(labels, d.times))
            lt, plan = board.play(t)
            assert lt <= board.best.length
            if lt <= s.deadline(1):
                assert s.check([dag], [plan], profile)
    assert len(found) == 2


def test_exact_ridge_and_batched_grades():
    cases = sp.practice(7, 24)
    batch = sp.Batch(cases)
    assert 0 < len(batch.active) < len(cases)
    x, y = batch.x[:14], batch.gain[:14]
    w, inv = np.zeros(sp.WIDTH), np.eye(sp.WIDTH)
    for i in range(9):
        w, inv = sp.update(w, inv, x[i], y[i])
    weights, direction = sp.options(w, inv, x[9:], y[9:])
    for j, ws in enumerate(weights):
        idx = list(range(9))+[9+j]
        np.testing.assert_allclose(ws, sp.ridge(x[idx], y[idx]), atol=1e-12)
    assert direction.shape == weights.shape
    values = batch.costs(batch.x@weights.T)
    for i, row in enumerate(batch.cases):
        assert values[i].tolist() == [row.cost(lambda z: z@w) for w in weights]
    np.testing.assert_array_equal(batch.costs(np.zeros(len(batch.x))),
                                  [r.cost(lambda z: np.zeros(len(z))) for r in cases])


def test_priority_filter_cannot_hide_length_changes_on_sample():
    for i in range(12):
        x, active, length, changed, _ = ds.evaluate(i)
        assert x.shape == (2*s.JOBS, len(ds.CUES))
        assert np.all(changed[~active] == length)
