from itertools import permutations
from random import Random

import pytest

from research.llm_rsi.phase3 import shuttle as m
from research.llm_rsi.phase3 import shuttle_check as audit
from research.llm_rsi.phase3 import shuttle_proof as p


def test_replay_and_reversal():
    g = m.Grid(3, 2)
    s = (4, 0, 2, 3, 1, 5)
    path = [(0, 1), (1, 4)]
    assert g.verify(s, path)
    assert g.verify(m.inverse(s), path[::-1])
    assert not g.verify(s, path[:1])
    assert not g.verify(s, [(2, 3), (1, 4)])
    assert not g.verify(s, [(1, 4), (0, 1)])
    with pytest.raises(ValueError):
        g.budget(s[:-1])
    assert g.sample(Random(9360), 5, 10) == g.sample(Random(9360), 5, 10)


def test_cut_and_event_soundness_with_six_tokens():
    g = m.Grid(3, 2)
    good, bad, mixed = g.census()
    assert (len(good), len(bad), mixed) == (376, 30, 36)
    for s in permutations(g.home):
        assert (s in good) == (m.inverse(s) in good)
        problem = p.events(g, s)
        ops = p.narrow(problem)
        if s not in good:
            continue
        assert ops is not None
        if s != g.home:
            assert any(m.swapped(s, a) in good for a in m.cut(g.next_sites(s)))
        assert p.narrow(problem, p.unary) is not None


def test_one_trace_is_exact_two_can_fail():
    g = m.Grid(3, 2)
    s = (2, 5, 3, 1, 4, 0)
    facts, first, _, ops = p.events(g, s)
    exact, count = audit.truth(g, s)
    assert count == 2
    pair = frozenset(facts.index(z) for z in ((2, 5), (0, 2)))
    assert pair not in exact
    assert p.pairs(len(facts), first, ops)(*pair)
    assert pair in p.joint(len(facts), first, ops, 2)
    assert pair not in p.joint(len(facts), first, ops, 3)
    assert audit.truth(g, (1, 0, 5, 4, 3, 2))[1] == 1


def test_mistake_passes_pairs_and_fails_triples():
    g = m.Grid(4, 2)
    s = (3, 6, 4, 5, 7, 2, 0, 1)
    assert g.budget(s) == 11 and m.cut(g.next_sites(s))
    problem = p.events(g, s)
    assert p.narrow(problem) is not None
    assert p.check_width(problem, 2)
    assert not p.check_width(problem, 3)


def test_two_traces_can_require_four_facts_to_describe_the_conflict():
    g = m.Grid(4, 2)
    s = (0, 1, 4, 6, 2, 7, 3, 5)
    assert audit.truth(g, s)[1] == 2
    asked = {(3, 3), (4, 4), (5, 7), (7, 5)}
    masks = set()

    def visit(t):
        masks.add(frozenset(asked.intersection(enumerate(m.inverse(t)))))
        for move in g.moves(tuple(s[i] for i in t)):
            visit(m.swapped(t, move))

    visit(g.home)
    assert asked not in masks
    assert all(asked - {f} in masks for f in asked)
