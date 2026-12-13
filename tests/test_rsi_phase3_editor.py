import ctypes as ct
from copy import deepcopy
from hashlib import sha256
import json
from random import Random

import numpy as np
import pytest

from research.llm_rsi.phase3 import decision, domain as d, editing, editor as e, recount_edits


def hash64(z):
    limit = (1 << 64)-1
    z &= limit
    z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & limit
    z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & limit
    return z ^ (z >> 31)


def independent_constructor(g, key, program):
    # Score via explicit neighbor sets instead of incremental counts.
    colors = {}
    adj = [set() for _ in range(g.n)]
    for u, v in g.edges:
        adj[u].add(v)
        adj[v].add(u)
    for t in range(g.n):
        open_set = set(range(g.n))-colors.keys()
        used = [{colors[x] for x in neighbors if x in colors} for neighbors in adj]

        def vertex(v):
            counts = [len(used[j]) for j in adj[v] & open_set]
            fields = dict(S=len(used[v]), D=len(adj[v]), C=len(adj[v] & colors.keys()),
                          U=len(counts), H=counts.count(2), T=len(counts)-counts.count(0),
                          F=int(len(used[v]) == 2))
            return sum(int(k[:2])*fields[k[2]] for k in program[:3]), hash64(key+t*g.n+v) >> 32

        v = max(sorted(open_set), key=vertex)

        def color(c):
            loses = [len(used[j]) for j in adj[v] & open_set if c not in used[j]]
            share = sum(colors.get(x) == c for j in adj[v] & open_set for x in adj[j])
            fields = dict(K=loses.count(2), F=loses.count(1), B=len(loses),
                          R=len(adj[v] & open_set)-len(loses), S=share,
                          P=list(colors.values()).count(c), E=int(c not in colors.values()))
            return (-sum(colors.get(j) == c for j in adj[v]),
                    sum(int(k[:2])*fields[k[2]] for k in program[3:6]),
                    hash64(key+g.n**2+3*t+c) >> 32)

        colors[v] = max(range(3), key=color)
    return tuple(colors[i] for i in range(g.n))


def test_constructor_with_independent_sets():
    kernel = e.Builder()
    rng = Random(225)
    for i in range(10):
        g = d.public_graph(i, 24)
        program = tuple(f"{rng.choice('+-')}{rng.randrange(10)}{rng.choice(fields)}"
                        for fields in (e.ORDER,)*3+(e.COLOR,)*3)+e.START[6:]
        code = e.compile_builder(program)
        out = (ct.c_int*g.n)()
        pairs = (ct.c_int*(2*len(g.edges)))(*(v for pair in g.edges for v in pair))
        # One repair scan returns the constructed assignment.
        bad = kernel.run(g.n, len(g.edges), pairs, 1, i, code, out)
        assert bad == sum(out[u] == out[v] for u, v in g.edges)
        assert tuple(out) == independent_constructor(g, hash64(i ^ 0x2c5bef19f084a1d3), program)
        code[1] = -1
        with pytest.raises(ValueError):
            kernel.solve(g, code, 11, 6)


def test_editor_bias_is_bounded_and_preserves_ties():
    weights = e.weights(np.arange(12))
    assert weights[-1]/weights[0] == 64
    assert np.all(e.weights(np.zeros(12)) == 1)
    first = np.arange(12) % 3
    assert np.all(e.weights(first)[first == 1] == 1)
    trials = [(e.START, e.NEUTRAL)]*6
    _, masks = e.edit(122, 3, e.START, trials, first)
    assert [len(set(m)) for m in masks] == list(e.WIDTHS)
    _, flat = e.edit(122, 3, e.START, trials, first, True)
    assert all(m == list(range(12)) for m in flat)


def test_credit_and_election_are_held_apart():
    scout = np.ones((13, 36, 2), dtype=int)
    scout[0, :18:6, 0] = 0
    scout[1, :24:6, 0] = 0
    table = e.effects(e.START, scout)
    assert table[0, :5].tolist() == [1, 1, 0, 1, 1]
    assert table[1, :5].tolist() == [-3, -3, 3, 0, -3]
    choices = [e.NEUTRAL, ("+1A",)*3, ("-1A",)*3]
    expected = [(int(v), 0) for v in table[:, 0]]
    assert editing.election(choices, table, expected) == [55, 66, 55]
    with pytest.raises(ValueError):
        e.priorities(("bad",)*3, table)


def test_counterfactual_masks_can_be_recovered():
    record = json.loads((d.HERE/"editing-5201.json").read_bytes())
    assert recount_edits.recount_edits(record) == record["gate"]["passed"]
    hist = record["results"]["adaptive"]["history"]
    assert any(h["changed_editor"] for h in hist[1:])
    slot = hist[1]["masks"][0]
    slot[0] = (slot[0]+1) % 12
    with pytest.raises(AssertionError):
        recount_edits.recount_edits(record)


def test_intervention_changes_only_editor():
    source = (d.HERE/"editing-5201.json").read_bytes()
    result = json.loads(source)["results"]["adaptive"]
    check = json.loads((d.HERE/"decision.json").read_bytes())
    assert check["source_sha256"] == sha256(source).hexdigest()
    rows = check["alternatives"]
    for label, choices, masks in decision.interventions(result["history"], 5201):
        row = rows[label]
        assert row["masks"] == masks
        assert row["winner"] == max(range(7), key=row["scout"].__getitem__)
        assert choices[row["winner"]] == tuple(row["s"])
        assert row["passes"] == editing.measure(row["hits"], editing.SIZES)
    assert rows["learned"]["hits"] == result["metrics"][4]["hits"]
    assert rows["learned"]["scout"] == result["history"][3]["scout"]
    assert rows["uniform"]["hits"] == rows["hits"]["hits"]


def test_freezing_editor_cannot_change_same_visit_candidates():
    live = json.loads((d.HERE/"editing-5201.json").read_bytes())["results"]["adaptive"]
    frozen = deepcopy(live)
    rows = {"first": frozen, "adaptive": live}
    for h in frozen["history"][1:]:
        h["teacher"] = 0
        h["v"] = frozen["history"][0]["v"]
    assert editing.check_prefix(rows) == 3
    frozen["history"][2]["masks"][0] = [-1]
    with pytest.raises(ValueError, match="unpaired"):
        editing.check_prefix(rows)


def test_gate_rejects_unused_editor_and_difficulty_ties():
    def row(p, size):
        stats = {k: dict(mean=p, d=size) for k in ("1", "4", "16")}
        return dict(metrics=[dict(passes=stats)])

    rows = dict(adaptive=row(.6, 136), first=row(.5, 112))
    assert editing.editor_test(rows, 2)["passed"]
    assert not editing.editor_test(rows, editing.STEPS)["passed"]
    assert not editing.editor_test(rows, None)["passed"]
    rows["first"] = row(.5, 136)
    assert not editing.editor_test(rows, 2)["passed"]


def test_fresh_seed_revised_the_editor_but_kept_the_solver():
    record = json.loads((d.HERE/"editing-5301.json").read_bytes())
    assert not recount_edits.recount_edits(record)
    assert record["editor_test"]["second"] == 5 and not record["editor_test"]["passed"]
    live, fixed = (record["results"][name] for name in ("adaptive", "first"))
    assert live["metrics"] == fixed["metrics"]
    for a, b in zip(live["history"], fixed["history"], strict=True):
        assert a["masks"] == b["masks"] and a["s"] == b["s"]
    assert a["trace"]["input_sha256"] != b["trace"]["input_sha256"]
    delta = []
    for x, y, slots in zip(a["trace"]["raw"], b["trace"]["raw"], a["masks"], strict=True):
        delta.append(sum(x.split()[i] != y.split()[i] for i in slots))
    assert all(delta) and sum(delta) == 17
    values = [e.priorities(h["v"], np.array(a["table"])) for h in (a, b)]
    assert np.flatnonzero(e.weights(values[0]) != e.weights(values[1])).tolist() == [5, 6]
    assert [max(row[0] for row in h["scout"][1:]) for h in (a, b)] == [37, 36]
