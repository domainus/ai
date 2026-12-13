from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase3 import portfolios as p, portfolio_test as trial
from research.llm_rsi.phase3 import harvest, irreducible as ir, teaching as t
from research.llm_rsi.phase3.pilot import ATTEMPTS, KS


def test_cardinality_and_errors():
    trace = {"raw": ["+3C+2D-1X+4T|"]*6}
    bank = p.offers([trace]*2, 14)
    assert len(bank) == 24 and tuple(np.sum(bank, axis=0)) == (0,)*10
    assert p.build(bank, range(6)) == p.build(bank, list(reversed(range(6))))
    for x in [(0,)*6, (0, 1, 2), (-1, 0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 24)]:
        with pytest.raises(ValueError):
            p.build(bank, x)
    for entry in [(0, 3), (1, 5+2), (1, 5), (1, 99), (1, 21+128), (1, -1)]:
        with pytest.raises(ValueError):
            p.deck([[entry]*24])


def objective(table, ids, rule):
    out = 0
    for event, unit, weight in rule:
        flag = 1 << p.responses.EVENT.index(event)
        for row in table:
            moves = [row[i][0] for i in ids if row[i][1] & flag]
            d = dict(graph=int(bool(moves)), total=len(moves), pair=len(set(moves)),
                     vertex=len({v for x in moves for v in divmod(x, 128)}))
            out += weight*d[unit]
    return out


def test_identity_free_coverage_matches_greedy_sets():
    pool = harvest.fixed()*3
    with ThreadPoolExecutor(1) as worker:
        table = p.exercise(pool, 48, worker)["observations"]
    for rule in [*p.RULES.values(), (("A", "vertex", 2), ("B", "pair", -3))]:
        chosen = []
        for _ in range(6):
            chosen.append(max((j for j in range(24) if j not in chosen),
                              key=lambda j: objective(table, chosen+[j], rule)))
        assert tuple(sorted(chosen)) == p.choose(table, rule)
    assert p.choose(table, ()) == tuple(range(6))


def test_per_course_limit_matches_exhaustive_selectors():
    rng = np.random.default_rng(54)
    names = ["X", "Y", "Z"]
    tables = [{name: rng.random((14, ATTEMPTS)) < rng.random() for name in names} for _ in range(3)]
    bound = trial.ceiling(tables, names)
    hits = [np.vstack([tab[n] for tab, n in zip(tables, picked)]).sum(axis=1)
            for picked in product(names, repeat=len(tables))]
    for k in KS:
        fail = min(sum(comb(ATTEMPTS-int(h), k) for h in hit) for hit in hits)
        assert bound[str(k)]["mean"] == pytest.approx(1-fail/(comb(ATTEMPTS, k)*42))
    achieved = [h.reshape(-1, len(t.RUNGS)).sum(axis=0) for h in hits]
    assert list(np.max(achieved, axis=0)) == bound["rung"]
    assert max(max((r for r, count in zip(t.RUNGS, h) if count >= 48), default=0)
               for h in achieved) == bound["d"]


def test_cost_and_pairing():
    graph = ir.assemble(183, [15]*3)
    systems = {"a": (harvest.fixed(), 4), "b": (harvest.fixed(), 6)}
    with ThreadPoolExecutor(1) as worker:
        result = trial.run_course([graph], 54, systems, worker, 3)
    costs = trial.recover(result, systems, 1, 3)
    assert np.array_equal(costs["a"], np.minimum(5, costs["b"]))
    assert result["starts"] == 6
