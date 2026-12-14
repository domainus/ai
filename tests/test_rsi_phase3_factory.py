from itertools import combinations
from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase3 import factory as f, factory_share as sh
from research.llm_rsi.phase3 import inflate as t, inflate_fast as fast


def test_geometric_book():
    for n in (5, 6):
        assert [set(v) for v in fast.book(n)] == [set(v) for v in t.atlas(n)]
    for n, count in [(5, 62), (6, 750), (7, 15358), (8, 98275)]:
        rows = fast.book(n)
        assert sum(map(len, rows)) == count
        tiles = t.species(n)
        expected = (1 << (4*n))-1
        for shape, row in zip(tiles, rows):
            cells = t.scale(shape)
            checked = set()
            for need, moves in row.items():
                assert len(moves) == 4 and sum({1 << i for _, i in moves}) == need
                left = expected
                for mask, i in moves:
                    assert mask & left == mask
                    left ^= mask
                    if (mask, i) not in checked:
                        piece = tuple(cells[k] for k in t.indices(mask))
                        assert t.anchor(piece) in t.forms(tiles[i])
                        checked.add((mask, i))
                assert not left


def test_workshop_kernel_and_deletions():
    rng = np.random.default_rng(776)
    n = 5
    full = (1 << len(t.species(n)))-1
    for _ in range(10):
        fct = f.plant(n, [full, int(rng.integers(1, full))])
        valid = [s for s in range(full+1)
                 if all(t.apply(t.atlas(n), s & k) & (s & k) == s & k for k in fct.sites)]
        assert fct.stock in valid
        assert all(s & ~fct.stock == 0 for s in valid)
        need = sh.single(fct)
        if not len(need):
            continue
        keys = rng.bit_generator.random_raw(len(need))
        p = rng.uniform(size=fct.count)
        for parent in [None, np.broadcast_to((fct.reach > 0).astype(np.uint8), need.shape)]:
            out, _ = f.build(fct, need, keys, p, parent)
            f.replay(fct, need, out)
            for job, bundle in zip(need, out):
                m, goal = f.bits(bundle), f.bits(job)
                choices = [z for z in valid if z & goal == goal]
                assert m in choices and all(z == m or z & ~m for z in choices)
                if parent is not None:
                    order = p.argsort()[::-1]
                    assert min(choices, key=lambda z: tuple((z >> int(i)) & 1 for i in order)) == m
        with pytest.raises(ValueError):
            f.replay(fct, need, np.zeros_like(need))


def test_concave_cost_and_exact_slope():
    for m in range(1, 15):
        for r in range(1, m+1):
            cost, slope = sh.law(m, r)
            for k in range(1, m+1):
                expected = 1.-comb(m-k, r)/comb(m, r)-r/m
                assert abs(expected-cost[k]) < 1e-14
                marginal = comb(m-1-k, r-1)/comb(m-1, r-1) if k < m else 0.
                assert abs(slope[k]-marginal) < 1e-14
                for j in range(1, m+1):
                    assert cost[j]-cost[k] <= r/m*slope[k]*(j-k)+1e-14


def test_simultaneous_edits_and_linking():
    rng = np.random.default_rng(717)
    a = sh.market(rng, 7, 5, 10)
    keys = rng.bit_generator.random_raw((4, a.m))
    initial, _ = f.build(a.plant, a.roots, keys[0], a.cost)
    history, _ = a.train(initial, keys[1:], "live")
    assert np.all(np.diff([a.value(h) for h in history]) <= 1e-10)
    final = history[-1]
    f.replay(a.plant, a.roots, final)
    orders = a.plant.requests(rng, 9, 10)
    f.replay(a.plant, orders, a.link(orders, final))
    # Species outside the viable core contribute neither a bill nor a rebate.
    full = np.broadcast_to((a.plant.reach > 0).astype(np.uint8), final.shape)
    assert a.m < a.plant.count
    assert np.isclose(a.value(full), a.cost[a.plant.reach > 0].sum() * (1-10/a.m))
    assert np.array_equal(a.train(initial, keys[1:], "fixed")[0][1], history[1])
    assert np.array_equal(a.train(initial, keys[1:], "live")[0][-1], final)


def test_exact_bill_and_arbitrarily_expensive_fixed_point():
    # Six tools. Four jobs can use either 0 or 1. All choose 0.
    values, slopes = sh.law(6, 2)
    p = np.array([10000., 1., 1., 1., 1., 1.])
    left = np.eye(6, dtype=int)
    right = left.copy()
    left[2:, 0] = 1
    right[2:, 1] = 1
    totals = []
    for bank in (left, right):
        c = bank.sum(0)
        exact = values[c] @ p
        items = [bank[[i, j]].max(0) @ p-p[i]-p[j] for i, j in combinations(range(6), 2)]
        assert np.isclose(exact, np.mean(items))
        assert np.all((bank-(right if bank is left else left)) @ (slopes[c]*p) <= 0)
        totals.append(exact)
    assert np.isclose(totals[0], 10000*totals[1])
