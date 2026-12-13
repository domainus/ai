from itertools import combinations
from random import Random

import numpy as np
import pytest

from research.llm_rsi.phase3 import cases as c, continuations as run, irreducible as ir
from research.llm_rsi.phase3 import obstruction as o, teaching as t

MENU = (t.BASE, *(tuple(int(k == f) for k in c.FEATURES) for f in "CDP"),
        (4,0,1,0,0,0,0,0,0,0), (1,0,0,0,0,1,0,2,0,0), (0,0,0,0,1,1,0,0,0,0), (0,)*10)


def test_deletion_minimal_and_limits():
    a = ir.draw(83, 15)
    a.validate()
    assert ir.coloring(o.size(a.g), a.g) is None
    graph = ir.assemble(12, [14, 14])
    assert ir.coloring(o.size(graph), graph) is None
    for e in Random(23).sample(graph, 4):
        assert ir.coloring(o.size(graph), set(graph)-{e}) is not None
    with pytest.raises(ValueError):
        ir.assemble(3, [17]*8)
    cycle = o.graph([(i, (i+1) % 128) for i in range(128)])
    assert c.Problem(cycle).solve(MENU, t.ROOT, 3, 0) is None
    with pytest.raises(ValueError):
        c.Problem(o.graph([(i, (i+1) % 129) for i in range(129)]))


def test_independent_checker_and_solver():
    assert c.Problem(o.K4).solve(MENU, t.ROOT, 1, 0) == ()
    assert c.verify(o.K4, (), 1) == 0
    for x in [o.K4[:-1], tuple(combinations(range(3), 2))]:
        with pytest.raises(ValueError):
            c.verify(x, (), 1)
        assert c.Problem(x).solve(MENU, t.ROOT, 10, 2) is None
    for n in (2, 3, 4):
        graph = ir.assemble(n, [13]*n)
        p = c.Problem(graph)
        for w in (t.ROOT, t.EXPERT):
            big = p.teach(MENU, w, 40, 1)
            small = p.teach(MENU, w, 3, 1)
            assert small["costs"] == [min(4, a) for a in big["costs"]]
            assert p.solve(MENU, w, 40, 1) == big["cases"][big["best"]]
            for cost, z in zip(big["costs"], big["cases"], strict=True):
                if z is not None:
                    assert c.verify(graph, z, 40) == cost
                    for bad in (z[:-1], z+(0,), (-1,)+z[1:], (True,)+z[1:]):
                        with pytest.raises(ValueError):
                            c.verify(graph, bad, 41)


def test_one_positive_intervention_can_make_whole_policy_worse():
    p = c.Problem(ir.assemble(2, [13]*3))
    new = (0, 1)+(0,)*18
    a, b = [p.teach(MENU, w, 64, 0) for w in (t.ROOT, new)]
    assert a["x"] == b["x"]
    i, j = a["best"], b["best"]
    paths = a["cases"][i], a["cases"][j], b["cases"][j]
    assert [z[0] for z in paths] == [2587, 406, 406]
    assert [c.verify(p.graph, z, 64) for z in paths] == [7, 5, 8]


def test_teacher_replay_and_exchangeability():
    graph = ir.assemble(29, [15]*3)
    demo = t.lesson((graph, MENU, [t.ROOT, t.ROOT, t.EXPERT], 32, 7))
    a, b, _ = demo["costs"]
    assert a == b
    x = demo["x"]
    p = np.random.default_rng(42).permutation(8)
    w = t.fit([(x, a)])
    assert w == t.fit([(np.array(x)[p], np.array(a)[p])])
    assert w != t.ROOT
    assert t.fit([(x, [5]*8)]) == t.ROOT
    assert np.count_nonzero(t.contrast([1]*4+[2]*4)) == 16


def test_charge_search_and_generated_tactics():
    b = run.budget()
    for arm in t.REGIMES:
        assert b["matched_G0"][arm] == b["training"][arm]+b["deployment_per_system"]
    assert b["forward_positions"] == 15936
    raw = "+1C-2D+1B+1R|"
    assert t.roster(dict(raw=[raw]*6))[2] == (1,-2,0,0,0,0,0,0,1,1)
    for invalid in ("+1C+1C-2M-3B|", raw[1:], raw+"|"):
        with pytest.raises(ValueError):
            t.roster(dict(raw=[invalid]*6))
