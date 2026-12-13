from itertools import combinations, product
from random import Random

import numpy as np
import pytest

from research.llm_rsi.phase3 import cases as c, implication as d, inquiry as a, inquiry_screen as trial
from research.llm_rsi.phase3 import irreducible as ir, links, obstruction as o, shortlist as h


def trigger(g, u, v):
    common = g[u] & g[v]
    return len(common) >= 2 or any(g[x] & g[w] for w in common for x in (u, v))


def test_first_reduction_exactly_predicted():
    cases = 0
    for key in range(16):
        g = {i: set(row) for i, row in enumerate(o.neighbors(ir.assemble(key, [15])))}
        assert not c.normalize(g)
        for u, v in combinations(sorted(g), 2):
            if u not in g[v]:
                child = d.branch(g, u, v, False)
                assert trigger(g, u, v) == (c.normalize(child) or len(child) < len(g))
                cases += 1
    assert cases > 500


def coin(key, i):
    mask = (1 << 64)-1
    v = (key+(i+1)*0x9e3779b97f4a7c15) & mask
    v = (v ^ (v >> 30))*0xbf58476d1ce4e5b9 & mask
    v = (v ^ (v >> 27))*0x94d049bb133111eb & mask
    return v ^ (v >> 31)


def region(g, pair):
    u, v = pair
    e, q = (d.facts(g, u, v, same) for same in (True, False))
    closed = e is None or q is None
    p, n = set(pair), g[u] | g[v]
    both, any_pair, contractions = set(), set(), set()
    for i in range(2):
        e0, q0 = ((x[i]-{pair}) if x else set() for x in (e, q))
        if not i:
            contractions.update(e0 | q0)
        both.update((e0 | q0) if closed else (e0 & q0))
        any_pair.update(e0 | q0)
    flatten = lambda edges: {x for edge in edges for x in edge}
    good = bool(both) or closed
    return dict(E=p, N=n, P=p if good else set(), C=p if closed else set(),
                F=set() if good else p, S=flatten(contractions),
                R=flatten(any_pair), X=flatten(any_pair)-flatten(both))


def test_causal_prefix_matches_independent_outcome_replay():
    bank = trial.link_screen.inherited()[0]
    menu = h.build(bank)
    configs = trial.systems(bank)
    key = 506
    graph = ir.assemble(key, [15]*4)
    problem = c.Problem(graph)
    g = {i: set(v) for i, v in enumerate(o.neighbors(graph))}
    assert not c.normalize(g)
    table, cap, prior = configs["joint"]
    old = links.solve(problem, menu, table, cap, key)
    assert a.solve(problem, menu, table, cap, key, prior) == old
    original = set(np.frombuffer(old[2], np.int32)[:16:2])
    raw = {}
    for u, v in combinations(sorted(g), 2):
        if v in g[u] or (128*u+v not in original and not trigger(g, u, v)):
            continue
        f = h.features(g, u, v)
        bonus = sum(row[2+8*min(f[row[0]], 7)+min(f[row[1]], 7)] for row in np.reshape(table, (6, 66)))
        raw[u, v] = 128*(trigger(g, u, v)+3*f[4]+f[0])+bonus
    orders = set()
    for name, codes in trial.RULES.items():
        proof, _, tape, cold = a.solve(problem, menu, table, cap, key, configs[name][2])
        assert cold == old[3]
        if proof is not None:
            a.verify(graph, proof, cap, name)
        log = {}
        for i, move in enumerate(np.frombuffer(tape, np.int32)[:16:2]):
            def value(pair):
                p, q = pair
                score = raw[pair]
                for code in codes:
                    target = g[p] & g[q] if code[3]=="M" else {p, q}
                    groups = [z[code[2]] for z in log.values()]
                    if code[3] != "V":
                        groups = [set().union(*groups)]
                    score += 128*int(code[0]+"1")*2**(int(code[1])-1)*sum(len(target & s) for s in groups)
                return score, coin(key ^ (p*128+q), i)
            pick = max(raw.keys()-log.keys(), key=value)
            assert divmod(int(move), 128) == pick
            log[pick] = region(g, pick)
        orders.add(tuple(log))
    assert len(orders) >= 4
    assert len({x[0] for x in orders}) == 1


def test_bank_ceiling_against_all_choices():
    rng = Random(532)
    tables = [{k: np.array([[rng.random() < .3 for _ in range(16)] for _ in range(7)])
               for k in ("X","Y","Z")} for _ in range(3)]
    upper, graph, all_starts = trial.ceiling(tables, ("X","Y","Z"))
    exact = [trial.measure(np.vstack([t[k] for t,k in zip(tables, choices)]).sum(axis=1), trial.t.RUNGS)
             for choices in product("XYZ", repeat=3)]
    for k in graph:
        assert upper[k]["mean"] == max(v[k]["mean"] for v in exact)
        assert upper[k]["mean"] <= graph[k]["mean"] <= all_starts[k]["mean"]
    assert upper["d"] == max(v["1"]["d"] for v in exact)


@pytest.mark.parametrize("bad", ["-4ZA", "p4EU", "+0EM", "+3ZV", "+1KX"])
def test_closed_language(bad):
    with pytest.raises(ValueError):
        a.setup("TPPPC", (bad,))
