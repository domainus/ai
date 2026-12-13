from itertools import combinations, product

import numpy as np
import pytest

from research.llm_rsi.phase3 import explain, typed


def test_first_solution_against_all_assignments():
    runs = 0
    for n, width, d in [(3, 4, 2), (4, 4, 1), (5, 4, 2), (4, 6, 3)]:
        full = np.array(list(product(range(width), repeat=n)))
        for k in range(160):
            rng = np.random.default_rng(k)
            g = tuple((i, j) for i, j in combinations(range(n), 2) if j == i+1 or rng.random() > .55)
            special = tuple(ij for ij in g if rng.random() > .5)
            h = typed.host(g, special, k, width, d, "PNHN"[k % 4])
            orders = rng.permuted(np.tile(np.arange(n), (6, 1)), axis=1)
            modes = np.tile(np.arange(24), len(orders))
            truth = np.all([h.labels[r, 0, full[:, i]] == h.labels[r, 1, full[:, j]]
                            for r, (i, j) in enumerate(g)], axis=0).any()
            hits, tr, imgs, events = explain.search(h, np.repeat(orders, 24, axis=0), modes, 10000)
            _, baseline, first = h.apply(orders, 10000)
            assert np.all(hits == truth)
            assert np.array_equal(tr[::24], baseline)
            assert np.all(tr.sum(1) == events[:, :, 3].sum(1))
            if truth:
                assert np.array_equal(imgs[::24], first)
                assert np.array_equal(imgs, np.repeat(imgs[::12], 12, axis=0))
            runs += len(hits)
    assert runs == 92160


def test_budget_and_unsigned_endpoints():
    graph = tuple((i, i+1) for i in range(31))
    h = typed.host(graph, (), 27, 64, 4)
    orders = np.arange(31, -1, -1)[None, :]
    for cap, solved in [(31, 0), (32, 1)]:
        hits, trace, _, _ = explain.search(h, orders, [19], cap)
        assert (int(hits[0]), int(trace.sum())) == (solved, cap)
    with pytest.raises(ValueError):
        explain.search(h, np.zeros_like(orders), [19], 32)
    with pytest.raises(ValueError):
        explain.search(h, orders, [24], 9)
    with pytest.raises(ValueError):
        explain.search(h, orders, [19], -1)
