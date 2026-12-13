from collections import Counter
from itertools import permutations
from random import Random

import pytest

from research.llm_rsi.phase3 import fold, foundry as f, irreducible as ir
from research.llm_rsi.phase3 import obstruction as o, recursive_rules as run, teaching as t


def prove(graph, library, cap=4):
    p, cost, deps = f.solve(graph, library, f.HAND, cap, 12, "full", Counter())
    assert p is not None and cost <= cap
    return p, deps


def test_derive_then_erase_links():
    lib = fold.Library()
    chain = f.chain(522, 0)
    for k, g in enumerate(chain):
        graph = o.shuffle(g.g, Random(k))
        p, links = prove(graph, lib)
        if k:
            assert k-1 in links
            with pytest.raises(ValueError):
                fold.replay(graph, p, ())
        tree = fold.inline(p, lib.facts)
        assert fold.replay(graph, tree, ())[1] == ()
        assert lib.add(fold.Fact(graph, p))
        assert not lib.add(fold.Fact(graph, p))
        assert lib.prefix(k).match(graph) is None
    assert len(lib.facts) == 7
    assert fold.search(graph, fold.Library(), f.HAND, t.EXPERT, 4, 12) is None


def test_orientation_and_validated_identity():
    lib = fold.Library()
    atom = ir.draw(44, 14)
    p, _ = prove(atom.g, lib)
    assert lib.add(fold.Fact(atom.g, p))
    sides = set()
    for j in range(10):
        z = ir.draw(50+j, 14)
        for i, (a, b) in enumerate(permutations((atom, z))):
            goal = o.shuffle(f.wheels.splice(a, b, Random(j)).g, Random(34))
            choices = fold.programs(goal, lib, False, Random(7), Counter())
            assert any(x[1+i] for x in choices)
            p, _ = prove(goal, lib, 10)
            if p[0] == "fold":
                sides.add(p[2][0] == "call")
                _, cut, l, r = p
                with pytest.raises(ValueError):
                    fold.replay(goal, ("fold", (*cut[:2], 0), l, r), lib.facts)
    assert len(sides) == 2
    with pytest.raises(ValueError):
        fold.replay(atom.g, ("call", 0, (0,)*o.size(atom.g)), lib.facts)
    with pytest.raises(ValueError):
        fold.replay(atom.g, ("rename", (True,), p), ())


def test_collision_and_cost():
    # On an independent chain even the first fold can match a recurring unlabeled atom.
    g = f.monitor(324, 3, 2)[1]
    first = f.chain(324, 0)[0].g
    assert run.exposure(g, [first]) == [0]
    with pytest.raises(ValueError):
        run.exposure(g, [g])
    assert f.TEST*len(f.RUNGS) == f.LINES*f.STEPS
    assert 9*(15-1)+1 <= 128
    assert fold.search(g, fold.Library(), f.HAND, t.EXPERT, 0, 0) is None
