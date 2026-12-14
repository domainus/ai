from itertools import combinations
from random import Random

import pytest

from research.llm_rsi.phase3 import inflate as t, inflate_logic as logic, inflate_census as c


def test_rules_are_geometric():
    for n, expected in [(5, 62), (6, 750)]:
        tiles = t.species(n)
        rules = t.atlas(n)
        assert expected == sum(map(len, rules))
        for tile, row in zip(tiles, rules):
            board = t.scale(tile)
            for need, ops in row.items():
                assert need == sum({1 << j for _, j in ops})
                pieces = []
                for mask, j in ops:
                    patch = tuple(board[k] for k in t.indices(mask))
                    assert t.anchor(patch) in t.forms(tiles[j])
                    pieces.append(patch)
                t.check([tiles[j] for j in t.indices(need)], board, pieces)
            assert not any(p & q == p for p in row for q in row if p != q)


def test_unlimited_iteration_and_counting():
    assert (["ABEKL", "ACFHIKL"], 118) in [
        (list(x), k) for x, k in c.pentomino()["basins"]]
    rng = Random(49)
    book, f, rows, result = c.survey(6)
    assert result["start"] == 6 and result["period"] == 1
    for _ in range(96):
        seed = u = rng.getrandbits(35)
        for row in rows:
            assert all(f.holds(p, seed) == bool(u & (1 << j)) for j, p in enumerate(row))
            u = t.apply(book, u)


def submenus(menu, k):
    for subset in combinations(t.indices(menu), min(k, menu.bit_count())):
        yield sum(1 << j for j in subset)


def test_width_witnesses_without_decision_diagrams():
    a = t.atlas(6)
    full = (1 << len(a)) - 1
    assert [t.name(q) for q in submenus(full, 3) if t.apply(a, q) == full] == ["ELY"]
    first = t.apply(a, t.code("ABGVd"))
    assert t.apply(a, first) == full
    assert all(t.apply(a, q) != full for q in submenus(first, 5))
    reached, queue = set(), [t.code("AGg")]
    while queue:
        q = queue.pop()
        if q in reached:
            continue
        reached.add(q)
        nxt = t.apply(a, q)
        assert nxt != full
        queue.extend(submenus(nxt, 3))
    u = t.code("AGg")
    for _ in range(5):
        assert u != full
        u = t.apply(a, u)
    assert u == full
    g = c.greedy(a)
    assert g["winners"] == ["HLY"] and g["unlock"] == ["JLN"]


def test_flat_checker_after_program_transfer():
    tiles = t.species(6)
    positions = [t.code(k) for k in ("LY", "JL", "HLY", "JLN", "E")]
    jobs, _ = t.compile_book(6, t.code("HY"), positions)
    drawing = jobs[4]
    allowed = [tiles[i] for i in (7, 24)]
    board = t.scale(tiles[4], 32)
    t.check(allowed, board, drawing)
    for broken in [drawing[:-1], drawing + drawing[:1]]:
        with pytest.raises(ValueError):
            t.check(allowed, board, broken)
