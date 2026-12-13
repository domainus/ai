from itertools import combinations

import numpy as np
import pytest

from research.llm_rsi.phase3 import cases, harvest, implication as d, irreducible as ir
from research.llm_rsi.phase3 import obstruction as o, probe_school as s, probe_trial as trial
from research.llm_rsi.phase3 import responses as r, teaching as t

SAMPLE = "-1FX-2PV+3CK+4ST+5NH-6BH|"
RECIPE = s.BASE+("-5FH", "+2PV", "-1CK", "+3ST", "-2NV", "+1BX")


def test_program_guards_and_charges():
    samples = s.words(dict(raw=[SAMPLE]*6))
    assert "".join(p[0][2] for p in samples) == r.EVENT[1:]
    with pytest.raises(ValueError):
        s.words(dict(raw=[SAMPLE.replace("BH", "NH")]*6))
    with pytest.raises(ValueError):
        s.words(dict(raw=[SAMPLE]*7))
    for bad in [("-5AT",)*8, ("+1",), ("+0XH",), ("+3GH",), ("-5FV ",)]:
        with pytest.raises(ValueError):
            r.compile_program(bad)
    b = trial.charges()
    assert b["paid"] == 12*(6*7*14+16*7*16)
    assert b["extra"] == b["pool"]-b["paid"] == 112


def test_identical_initial_policy_and_no_residual_update_when_muted():
    menu = harvest.fixed()
    for i in (4, 8, 110, 111):
        p = cases.Problem(ir.assemble(i, [15]*4))
        a = r.run(p, menu, s.BASE, 16, 4)
        assert r.run(p, menu, RECIPE, 16, 4, "frozen") == a
        assert r.run(p, menu, RECIPE, 16, 4, "mute")[:2] == d.solve(p, menu, t.EXPERT, 16, 4, "agree")
        assert r.run(p, menu, s.BASE+("-5FH",), 16, 4, "blind") == r.run(
            p, menu, s.BASE+("-5AH",), 16, 4)
        for mode in r.CONTROL:
            z, stats, tape = r.run(p, menu, RECIPE, 16, 4, mode)
            assert tape[:64] == a[2][:64]
            assert len(tape) == 64*(stats[0]+stats[3]+stats[4])
            if z is not None:
                assert d.verify(p.graph, z, 16, "agree") == len(z)
        assert r.run(p, menu, s.BASE, 16, 4) == a


def data(g, a, b):
    x, y = g[a], g[b]
    deg = len(x)+len(y)
    low = min(len(x), len(y))
    paths = sum(j in g[i] for i in x for j in y)
    u, v = [sum(j in g[i] for i, j in combinations(s, 2)) for s in (x, y)]
    return (len(x & y), deg, low, deg-2*low, paths, u+v,
            sum(len(g[i]) == 3 for s in (x, y) for i in s), int(len(x & y)>1), int(paths>0), min(u, v))


def profile(g, a, b):
    x = data(g, a, b)
    return min(3, x[0]), min(5, x[2]), min(5, x[4]), min(5, x[5])


def coins(key):
    mask = 2**64-1
    for i in range(1, 9):
        x = (key+0x9e3779b97f4a7c15*i) & mask
        x = ((x ^ (x >> 30))*0xbf58476d1ce4e5b9) & mask
        x = ((x ^ (x >> 27))*0x94d049bb133111eb) & mask
        yield x ^ (x >> 31)


def test_reconstruct_all_observations_and_next_moves_in_python():
    p = cases.Problem(ir.assemble(4, [15]*4))
    menu = harvest.fixed()
    _, _, tape = r.run(p, menu, RECIPE, 12, 4)
    rows = np.frombuffer(tape, dtype=np.int32).reshape(-1, 8, 2)
    assert len(rows) >= 2
    g = {i: set(v) for i, v in enumerate(o.neighbors(p.graph))}
    assert not cases.normalize(g)
    pairs = {}
    for move, mask in rows[0].tolist():
        a, b = divmod(move, 128)
        facts = d.consequences(g, [(a, b)], True)
        hit = facts is None or any(facts)
        edge, equal = [d.branch(g, a, b, flag) for flag in (False, True)]
        ec, qc = cases.normalize(edge), cases.normalize(equal)
        left = ec or len(edge) < len(g)
        right = qc or len(equal) < len(g)-1
        active = [True, not hit, hit, ec or qc, hit and not (ec or qc),
                  not (left or right), left and right]
        assert mask == sum(1 << i for i, bit in enumerate(active) if bit)
        pairs[a, b] = {c for c, on in zip(r.EVENT, active) if on}
    h = {i: v.copy() for i, v in g.items()}
    assert not d.apply(h, d.consequences(g, pairs, True))
    assert not cases.normalize(h)
    priorities = [[] for _ in menu]
    for i, j in combinations(sorted(h), 2):
        if i in h[j]:
            continue
        move = 128*i+j
        x = data(h, i, j)
        change = 0
        for (a, b), events in pairs.items():
            count = dict(X=int((a, b) == (i, j)), V=len({a, b} & {i, j}),
                         K=len(g[a] & g[b] & {i, j}), T=len((g[a] | g[b]) & {i, j}),
                         H=int(profile(g, a, b) == profile(h, i, j)))
            for sign, digit, event, where in RECIPE:
                if event in events:
                    change += (-1 if sign == "-" else 1)*2**(int(digit)-1)*count[where]
        for k, coin in enumerate(coins(4 ^ move)):
            base = sum(a*b for a, b in zip(x, menu[k]))
            priorities[k].append((base+change, coin, move))
    assert [max(p)[2] for p in priorities] == list(rows[1, :, 0])


def test_bank_does_not_see_previous_changes_and_scout_cannot_see_second_half():
    samples = s.words(dict(raw=[SAMPLE]*6))
    current = {k: RECIPE[:2] for k in s.pupils()}
    panel = s.contest(current, samples, 2)
    assert panel["full.bank"][0] == s.BASE
    assert panel["full.live"][0] == RECIPE[:2]
    costs = {p: [13]*14 for group in panel.values() for p in group}
    costs[panel["full.live"][2]] = [13]*7+[4]*7
    after, log = s.select(current, panel, costs)
    assert log["full.live"]["choice"] == 2 and log["scout.live"]["choice"] == 0
    assert after["full.bank"] == after["scout.live"] == RECIPE[:2]
    assert after["full.live"] == RECIPE[:2]+("-2PV",)


def test_paired_attempts_preserve_scope_strength_and_alter_only_trigger():
    samples = s.words(dict(raw=[SAMPLE]*6))
    for i in range(s.STEPS):
        contest = s.contest(s.pupils(("live", "attempt")), samples, i)
        assert len(contest["full.attempt"]) == 7
        for a, b in zip(contest["full.live"][1:], contest["full.attempt"][1:], strict=True):
            assert a[:-1] == b[:-1] == s.BASE
            assert a[-1][2] != "A" and b[-1] == a[-1][:2]+"A"+a[-1][3]


def test_6602_distilled_recipes_produce_identical_traces():
    from research.llm_rsi.phase3 import probe_review as review
    original, _ = review.replay(6602)
    menu = harvest.fixed()
    for i in (71, 73, 77, 79):
        p = cases.Problem(ir.assemble(i, [15]*5))
        for key, new in [("full.6", ("-1AV", "-4SK", "-4SV")),
                         ("scout.6", ("-1FV", "-4SK", "-1FH"))]:
            old = tuple(original["systems"][key][0])
            assert r.run(p, menu, old, 12, 0) == r.run(p, menu, s.BASE+new, 12, 0)
