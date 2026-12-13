import pytest

from research.llm_rsi.phase3 import cases as c, irreducible as ir, prefix, teaching as t


MENU = (t.BASE, (0,)*10) + tuple(tuple(int(k == f) for k in c.FEATURES) for f in "CDXPTL")


def test_clipped_prefix_matches_all_forced_teachers():
    for r in (2, 3, 4):
        problem = c.Problem(ir.assemble(40+r, [14]*r))
        for w in prefix.BANK:
            teach = problem.teach(MENU, w, 32, r)
            for cap in (2, 16, 32):
                for depth in (0, 1):
                    proof, used = prefix.best(problem, MENU, [w], depth, cap, r)
                    expected = teach["costs"][teach["best"]] if not depth else min(teach["costs"])
                    assert used > 0
                    assert min(expected, cap+1) == (c.verify(problem.graph, proof, cap)
                                                    if proof is not None else cap+1)


def test_optimization_bound_and_prefix_clipping():
    p = c.Problem(ir.assemble(9, [14]*4))
    last = 65
    for depth in (0, 1, 2):
        proof, _ = prefix.best(p, MENU, prefix.BANK, depth, 64, 9001)
        length = c.verify(p.graph, proof, 64)
        assert length <= last
        assert prefix.best(p, MENU, prefix.BANK, depth, length-1, 9001)[0] is None
        shorter = prefix.best(p, MENU, prefix.BANK, depth, length, 9001)[0]
        assert length == c.verify(p.graph, shorter, length)
        last = length
    with pytest.raises(ValueError):
        prefix.best(p, MENU, (), 1, 64, 9)
