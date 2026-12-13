from collections import Counter

import pytest

from research.llm_rsi.phase3 import fold, foundry as f, preplan as p, prefix, teaching as t
from research.llm_rsi.phase3 import obstruction as o


def test_unresolved_parent_blocks_descendants():
    source = f.chain(522, 0)
    g, h = source[0].g, source[1].g
    plans = p.Plan()
    plans.assume(g)
    child, _, uses = p.candidate(h, plans, f.HAND, 12, "full", Counter(), None)
    assert uses == (0,)
    lib, mask = p.resolve([(g, None, ()), (h, child, uses)])
    assert mask == [False, False] and not lib.facts
    parent, _, _ = p.candidate(g, fold.Library(), f.HAND, 12, "full", Counter(), None)
    assert parent
    lib, mask = p.resolve([(g, parent, ()), (h, child, uses)])
    assert mask == [True, True] and lib.match(h) is not None


def test_charge_duplicate_jobs_once_each_and_deduplicate_facts():
    g = f.chain(522, 0)[0].g
    h = o.relabel(g, list(range(o.size(g)))[::-1])
    lib, log = p.plan([[g, h]], [f.HAND], 13, "full")
    assert log["slots"] == [0, 0] and log["stats"]["provisional"] == 2
    assert len(lib.facts) == 1 and log["consumed"] == sum(x[0] for x in log["traces"])
    proof = p.candidate(h, fold.Library(), f.HAND, 12, "full", Counter(), None)[0]
    index = p.Plan()
    slots = [index.assume(g), index.assume(h)]
    lib, ok = p.resolve([(g, None, ()), (h, proof, ())], index, slots)
    assert ok == [False, True] and lib.facts[0].graph == g


def test_colorable_near_misses():
    lib = fold.Library()
    for crit in f.chain(522, 0)[:3]:
        g = crit.g
        proof, _, _ = p.candidate(g, lib, f.HAND, 12, "full", Counter(), None)
        assert proof
        lib.add(fold.Fact(g, proof))
        for edge in g[::4]:
            reduced = tuple(e for e in g if e != edge)
            assert all(crit.deleted[edge][i] != crit.deleted[edge][j] for i, j in reduced)
            for mode in ("full", "one"):
                assert p.candidate(reduced, lib, f.HAND, 12, mode, Counter(), None)[0] is None
            with pytest.raises(ValueError):
                fold.replay(reduced, proof, lib.facts)


def test_reset_columns_ignore_object_order(monkeypatch):
    reset = dict(students={a: [] for a in sorted(t.RESET_ORDER)},
                 examples=[dict(x=[], costs=list(range(len(t.RESET_ORDER)))) for _ in range(7)])
    monkeypatch.setattr(t, "fit", lambda rows: [cost for _, cost in rows])
    assert prefix.refit({"resets": {"test": reset}}, "test", True) == [0, 0, 0, 7, 7, 7, 7]
