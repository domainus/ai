from itertools import combinations, product

import pytest

from research.llm_rsi.phase3 import cases as c, domain, implication as d, irreducible as ir
from research.llm_rsi.phase3 import foundry, obstruction as o, teaching as t


def test_fork_relations_on_all_five_vertex_graphs():
    edges = list(combinations(range(5), 2))
    colors = [(0, *s) for s in product(range(3), repeat=4)]
    differences = {p: {e for e in edges if p[e[0]] != p[e[1]]} for p in colors}
    for mask in range(1 << len(edges)):
        g = {i: set() for i in range(5)}
        subset = {e for i, e in enumerate(edges) if mask >> i & 1}
        for a, b in subset:
            g[a].add(b)
            g[b].add(a)
        valid = [ds for ds in differences.values() if ds >= subset]
        for e in set(edges)-subset:
            for equal in [False, True]:
                rel = d.facts(g, *e, equal)
                for ds in valid:
                    if (e in ds) != equal:
                        assert rel is not None
                        assert rel[1] <= ds and rel[0].isdisjoint(ds)


def test_open_pair_can_teach_a_new_relation_on_a_colorable_graph():
    graph = domain.public_graph(60, 14).edges
    g = {i: set(v) for i, v in enumerate(o.neighbors(graph))}
    assert not c.normalize(g)
    assert d.consequences(g, [(0, 1)], False) == (set(), set())
    z = d.consequences(g, [(0, 1)], True)
    assert z == (set(), {(1, 2), (7, 9)})
    assert ir.coloring(14, graph) is not None
    for i, j in z[1]:
        merged = o.graph(set((min(a, b), max(a, b)) for u, v in graph
                             for a, b in [(i if u == j else u, i if v == j else v)]))
        assert ir.coloring(14, merged) is None
    assert not d.apply(g, z) and 9 in g[7] and 2 in g[1]


def test_direct_and_common_rounds_replay_and_match_original_paths():
    for n in (2, 4, 7):
        graph = ir.assemble(n, [15]*n)
        p = c.Problem(graph)
        for mode in d.METHODS:
            z, s = d.solve(p, foundry.HAND, t.EXPERT, 48, n, mode)
            assert d.verify(graph, z, 48, mode) == len(z) == s[0]+s[3]+s[4]
            if mode == "branch":
                assert tuple(row[1+row[0]] for row in z) == p.solve(foundry.HAND, t.EXPERT, 48, n)
            else:
                assert s[1] > 0 and s[3] > 0
                with pytest.raises(ValueError):
                    d.verify(graph, z, 48, "branch")
            if mode == "agree" and n == 4:
                assert s[2] == 15
            assert d.solve(p, foundry.HAND, t.EXPERT, len(z), n, mode) == (z, s)
            assert d.solve(p, foundry.HAND, t.EXPERT, len(z)-1, n, mode)[0] is None
            for bad in [z[:-1], z+z, ((11, *z[0][1:]),)+z[1:], ((z[0][0], -1, *z[0][2:]),)+z[1:]]:
                with pytest.raises(ValueError):
                    d.verify(graph, bad, 48, mode)
            assert d.solve(c.Problem(graph[1:]), foundry.HAND, t.EXPERT, 48, n, mode)[0] is None


def test_reject_spurious_deductions_and_false_statements():
    with pytest.raises(ValueError):
        d.apply({0: set()}, (set(), set()))
    assert d.apply({0: set(), 1: set()}, ({(0, 1)}, {(0, 1)}))
    for mode in d.METHODS:
        z, counts = d.solve(c.Problem(o.K4), foundry.HAND, t.EXPERT, 3, 0, mode)
        assert counts == [0]*5 and d.verify(o.K4, z, 3, mode) == 0
        assert d.solve(c.Problem(o.K4[:-1]), foundry.HAND, t.EXPERT, 3, 0, mode)[0] is None
        with pytest.raises(ValueError):
            d.verify(o.K4[:-1], (), 3, mode)
        with pytest.raises(ValueError):
            d.solve(c.Problem(o.K4), foundry.HAND, t.EXPERT, 97, 0, mode)


def test_winner_follows_the_actual_leader_even_when_it_changes():
    p = c.Problem(ir.assemble(4, [15]*4))
    z, _ = d.solve(p, foundry.HAND, t.EXPERT, 48, 4, "winner")
    row = p.teach(foundry.HAND, t.EXPERT, 1, 4)
    assert row["best"] == 5
    original = p.solve(foundry.HAND, t.EXPERT, 48, 4)
    assert z[0] == (9,)+(original[0],)*8
    assert d.verify(p.graph, z, 48, "winner") == len(z)
    combined, _ = d.solve(p, foundry.HAND, t.EXPERT, 48, 4, "agree")
    with pytest.raises(ValueError, match="single probe"):
        d.verify(p.graph, combined, 48, "winner")


def test_agreement_can_win_even_with_no_rejected_alternative():
    graph = ((0, 2), (0, 10), (0, 11), (1, 3), (1, 5), (1, 11), (2, 5), (2, 10),
             (3, 4), (3, 6), (4, 7), (4, 8), (4, 11), (5, 6), (5, 7), (5, 8),
             (6, 7), (6, 9), (7, 11), (8, 9), (9, 10))
    g = {i: set(v) for i, v in enumerate(o.neighbors(graph))}
    assert not c.normalize(g)
    assert d.consequences(g, [(2, 6)], True) == (set(), {(9, 11)})
    assert d.consequences(g, [(2, 6)], False) == (set(), set())
    proof = ((9,)+(262,)*8, (9,)+(5,)*8)
    assert d.verify(graph, proof, 2, "winner") == 2
    for flag in (False, True):
        h = d.branch(g, 2, 6, flag)
        assert not c.normalize(h) and len(h) == 9
