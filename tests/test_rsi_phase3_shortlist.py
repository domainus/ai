from fractions import Fraction
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from research.llm_rsi.phase3 import shortlist as h, shortlist_school as s, shortlist_trial as trial
from research.llm_rsi.phase3 import cases, irreducible as ir, obstruction as o, responses as r

TRACES = [{"raw": ["+1C+3P+4B-2D|", "+1X-2T+3L+2R|", "-1D-4C+2T-1B|"]*2}]*2
PROGRAM = ("+4PCP", "-1BML", "-9NTD", "+6CRC", "-8SXT", "+5FRH")


@pytest.fixture(scope="module")
def bank():
    with ThreadPoolExecutor(1) as pool:
        return h.prepare(TRACES, 438, pool)


def test_training_function_matches_exact_posterior(bank):
    for rot in (0, 12):
        fitted = np.asarray(h.fit(bank, PROGRAM, rot)).reshape(6, 66)
        for code, table in zip(PROGRAM, fitted, strict=True):
            i, j = table[:2]
            assert cases.FEATURES[i]+cases.FEATURES[j] == code[3:]
            values = [[] for _ in range(64)]
            for row, x in zip(bank["observations"], bank["features"], strict=True):
                for n, v in enumerate(x):
                    label = row[n-rot][1] >> r.EVENT.index(code[2]) & 1
                    values[8*min(v[i], 7)+min(v[j], 7)].append(label)
            prior = Fraction(sum(map(sum, values)), 288)
            for z, labels in enumerate(values):
                score = (sum(labels)+4*prior)/(4+len(labels))-prior
                assert table[z+2] == round(128*score*2**(int(code[1])-1)*int(code[0]+"1"))
    for bad in [("+0FPS",), ("+1PC",), PROGRAM*2]:
        with pytest.raises(ValueError):
            h.fit(bank, bad)


def coins(key):
    m = 2**64-1
    for j in range(1, 9):
        v = (key+j*0x9e3779b97f4a7c15) & m
        v = (v ^ (v >> 30))*0xbf58476d1ce4e5b9 & m
        v = (v ^ (v >> 27))*0x94d049bb133111eb & m
        yield v ^ (v >> 31)


def test_first_menu_by_enumeration_and_no_bonus_trace_parity(bank):
    menu = h.build(bank)
    table = h.fit(bank, PROGRAM)
    for k in (2, 7, 32, 88):
        graph = ir.assemble(k, [15]*4)
        p = cases.Problem(graph)
        g = {i: set(v) for i, v in enumerate(o.neighbors(graph))}
        assert not cases.normalize(g)
        offers = [[] for _ in menu]
        for a, b in combinations(sorted(g), 2):
            if b in g[a]:
                continue
            move = a*128+b
            v = h.features(g, a, b)
            bonus = sum(row[2+8*min(v[row[0]], 7)+min(v[row[1]], 7)]
                        for row in np.asarray(table).reshape(6, 66))
            for j, coin in enumerate(coins(k ^ move)):
                raw = sum(x*y for x, y in zip(menu[j], v, strict=True))
                offers[j].append((raw, coin, -move, bonus))
        proof, stats, tape, cold = h.solve(p, menu, table, 8, k)
        expected = []
        for i, row in enumerate(offers):
            top = sorted(row, reverse=True)[:8]
            assert [-v[2] for v in top] == np.frombuffer(cold, np.int32).reshape(8, 8)[i].tolist()
            val = max(top, key=lambda z: (-z[2] not in expected, z[0]*128+z[3]))
            expected.append(-val[2])
        assert expected == np.frombuffer(tape, np.int32)[:16:2].tolist()
        assert len(set(expected)) == 8
        if proof is not None:
            s.implication.verify(graph, proof, 8, "agree")
        old = h.solve(p, menu, h.fit(bank, ()), 12, k, False)
        assert old[:3] == r.run(p, menu, h.p.START, 12, k)
        assert old[3] == cold
        assert h.solve(p, menu, table, 8, k) == (proof, stats, tape, cold)


def test_tournament_reset_and_price(bank):
    pattern = "".join(PROGRAM)+"|"
    samples = s.words(dict(raw=[pattern]*6))
    now = s.entrants()
    assert "".join(p[0][2] for p in samples) == r.EVENT[1:]
    rounds = []
    for g in range(6):
        table = s.contest(now, samples, g)
        costs = {h.digest(v): np.full(12, 7) for row in table.values() for v in row}
        for arm, row in table.items():
            costs[h.digest(row[1])][:6] = 5
            costs[h.digest(row[2])][6:] = 3
        now, log = s.decide(now, table, costs)
        rounds.append({"review": log})
    assert all(0 <= len(rule) <= 6 for rule in now.values())
    assert now["full.live"] != now["scout.live"]
    result = trial.graduates(rounds, [bank]*6, bank)
    assert result["G0"][0] == (0,)*396 and result["pool"][1] == 7
    price = trial.charges()
    assert price["total"] == 12*36+6*7*12*6+6*5*7*16*6
    assert 0 <= price["pool"]-price["total"] < price["attempts"]
    assert price["forward"] == 144*332+36*478


def test_two_points_is_an_inclusive_boundary():
    def starts(hits):
        return np.arange(16)[None, :] < np.array(hits)[:, None]

    rows = [dict(control=starts([16]*149+[13, 1]+[0]*59), live=starts([16]*154+[2]+[0]*55))]
    assert trial.pass_rate(rows, "live", 4)-trial.pass_rate(rows, "control", 4) == Fraction(1, 50)
