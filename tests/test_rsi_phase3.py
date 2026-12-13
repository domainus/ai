"""Fast checks of the public system pilot, without the model or a private exam."""

from math import comb
import json

import numpy as np
import pytest

from research.llm_rsi.phase3 import domain as d, loop, pilot, proposer, recount


def test_coloring_certificate_and_deterministic_repair():
    triangle = d.Graph(9, ((0, 1), (0, 2), (1, 2)), 0)
    assert d.oracle(triangle, [0, 1, 2]+[0]*6)
    assert not d.oracle(triangle, [0, 0, 2]+[0]*6)
    assert not d.oracle(triangle, [0, 1, 2]+[0]*5)
    assert not d.oracle(triangle, [0, 1, 2]+[3]*6)
    engine = d.Engine()
    for i, n in enumerate((12, 32, 48, 96)):
        graph = d.public_graph(i, n, bool(i % 2))
        assert graph == d.public_graph(i, n, bool(i % 2))
        for term in d.FEATURES:
            code = d.compile_rule((f"-9{term}A",)+d.INITIAL[1:])
            first = engine.solve(graph, code, 10+i, 2)
            assert first == engine.solve(graph, code, 10+i, 2)
            bad, colors = first
            assert bad == sum(colors[u] == colors[v] for u, v in graph.edges)
            assert (bad == 0) == d.oracle(graph, colors)


def test_fixed_interpreter_only():
    for token in ["+1ZZ", "+0OF", "+3BA+", "A1FA", "exec", "+.NN"]:
        with pytest.raises(ValueError):
            d.compile_rule((token,)*6)
    with pytest.raises(ValueError):
        loop.select(("-3K",)*3, np.zeros((6, 7), int))
    with pytest.raises(ValueError):
        loop.panel(1, "private")
    assert len(proposer.GRAMMAR) == 43
    assert loop.K == 5


def test_budget_and_disjoint_public_panels():
    sets = [{g.key for g in loop.panel(333, r)} for r in ("scout", "jury", "monitor")]
    assert len(set.union(*sets)) == sum(map(len, sets)) == 144
    b = pilot.work(5101)
    assert b["forward_positions"] == 16620
    assert b["improvement"]["restarts"] == 7560
    assert b["monitor"]["restarts"] == 6912
    assert b["improvement"]["state_scans"] == 2116800


def test_frontier_is_at_least_half_and_nonmonotone():
    m = pilot.measure([0, 8, 1, 9], (12, 24, 36, 48))
    assert m["1"]["d"] == 48
    assert m["4"]["rung"][1] == 1-comb(8, 4)/comb(16, 4)
    assert m["4"]["rung"][2] == .25
    assert m["16"]["mean"] == .75
    assert pilot.measure([8, 7], (12, 24))["1"]["d"] == 12
    assert pilot.measure([0, 0], (12, 24))["16"]["d"] == 0
    for bad in (-1, 17):
        with pytest.raises(ValueError):
            pilot.measure([bad], (12,))


def test_test_program_changes_attention_and_offspring_inherit_slots():
    table = np.arange(36*7).reshape(36, 7)
    assert loop.select(loop.BASE_V, table).tolist() == list(range(18))
    assert loop.select(("+2N",)*3, table).tolist() == list(range(18, 36))
    proposals = [(("+1GA",)*6, loop.BASE_V)]*6
    for flat, gen in [(True, 3), (False, 1), (False, 4)]:
        children = loop.offspring(d.INITIAL, proposals, 1, gen, flat)
        edits = [sum(a != b for a, b in zip(x, d.INITIAL)) for x in children]
        assert edits == [0]+([6]*6 if flat or gen == 1 else list(range(1, 7)))


def test_public_result_and_promotion_history():
    row = json.loads((d.HERE / "pilot-5101.json").read_bytes())
    assert not recount.recount(row)
    row["results"]["adaptive"]["history"][0]["teacher"] = 0
    with pytest.raises(AssertionError):
        recount.recount(row)
