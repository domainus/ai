import json
from random import Random

import pytest

from research.llm_rsi.phase3 import derivation as d, horn as h, irreducible as ir, obstruction as o
from research.llm_rsi.phase3.domain import HERE


def test_certificate_and_no_bounded_negative_inference():
    raw = json.loads((HERE/"derivation.json").read_text())
    assert raw == json.loads(json.dumps(d.certificate()))
    assert [r["single_splits"] for r in raw["rows"][:12]] == [None, 18, 9]+9*[0]
    g, _ = list(d.series(1))[1]
    bank = (d.source(7, (2, 3, 1)),)
    assert d.occurs(bank[0], g)
    assert h.solve(g, bank, fuel=7).state == 0
    assert h.solve(g, bank, fuel=8).state == 1


def test_checker_rejects_forged_applications():
    g, _ = list(d.series(1))[1]
    rule = d.source(7, (2, 3, 1))
    (step,) = h.solve(g, (rule,)).steps
    _, show = step
    for bad in ((), (step, step), ((1, show),), ((0, show[:-1]),),
                ((0, (1,)+show[1:]),), ((0, show[:-1]+(12,)),)):
        with pytest.raises(ValueError):
            h.replay(g, (rule,), bad)
    # The residue of a non-contradictory occurrence does not imply the opposite.
    assert h.complement(rule.edges, rule, show) is None
    with pytest.raises(ValueError):
        h.solve(((0, 2**32+1),))
    with pytest.raises(ValueError):
        h.Pattern(rule.edges, (0, 2, 0))


def test_random_relabeling_and_colorable_controls():
    bank = (d.source(7, (2, 3, 1)), d.source(1, (1, 6, 0)))
    for k in range(1, 6):
        for j in range(6):
            g, _ = list(d.series(k))[-1]
            g = o.shuffle(g, Random(j))
            negative = g[:j]+g[j+1:]
            colors = ir.coloring(o.size(g), negative)
            assert colors and all(colors[i] != colors[t] for i, t in negative)
            assert h.solve(negative, bank).state != 1
            trial = h.solve(g, bank)
            if trial.state == 1:
                assert h.replay(g, bank, trial.steps) == len(trial.steps)
            for rule in bank:
                scan = h.solve(g, (rule,), cap=1, scan_only=True)
                assert scan.extensions < h.BOUND
                # An already adjacent inequality has no effect and is skipped.
                if rule.head[2]:
                    assert bool(scan.steps) == d.occurs(rule, g)
