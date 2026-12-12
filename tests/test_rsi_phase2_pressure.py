from itertools import combinations, permutations

import numpy as np
import pytest

from research.llm_rsi.phase2 import pressure, protocol
from research.llm_rsi.phase2.search import binary_law
from research.llm_rsi.phase2.runtime import rng


def test_joint_pair_forecast_matches_first_positive_formula():
    stream = rng("test phase 2 pressure")
    vote = stream.random((5, 64, 3)) > .57
    valid = stream.random((5, 64)) < .17
    valid[0] = True
    valid[-1] = False
    vote[2] = False
    for assume in (False, True):
        predicted = pressure.project(vote, valid, assume)
        for i, row in enumerate(valid):
            p = row.mean()
            rates = []
            for mask in (row, ~row):
                x = vote[i, mask]
                if not len(x):
                    rates.append(0.)
                elif assume:
                    rates.append(sum(x[:, j].mean()*x[:, k].mean()
                                     for j, k in combinations(range(3), 2))/3)
                else:
                    rates.append(np.array([sum(r) for r in x]).choose([0., 0., 1/3, 1.]).mean())
            for k, n in enumerate(protocol.SEARCH):
                assert predicted[i, k] == pytest.approx(binary_law(p, *rates, n), abs=1e-14)


def test_dependence_subtracts_prompt_mixing_and_counts_draws():
    x = np.zeros((10, 128, 3), bool)
    x[0] = True
    take = np.ones((10, 128), bool)
    assert pressure.within(x, take) == {"eligible": 10, "difference": 0.}
    t = rng(332).random((6, 5, 3)) > .7
    ok = rng(933).random((6, 5)) < .7
    check = []
    for values, mask in zip(t, ok, strict=True):
        v = values[mask]
        if len(v) < 2:
            continue
        for a, b in combinations(range(3), 2):
            cross = np.mean([r[a] and s[b] for r, s in permutations(v, 2)])
            check.append((v[:, a] & v[:, b]).mean()-cross)
    assert pressure.within(t, ok)["difference"] == pytest.approx(np.mean(check))


def test_first_rank_and_margins_have_named_denominators():
    stream = rng("pressure")
    raw = stream.normal(size=(8, 128, 3, 4))
    coin = stream.integers(3, size=(8, 128))
    y = stream.integers(4, size=(8, 128), dtype=np.uint8)
    summary, extra = pressure.conditions(raw, raw, coin, y)
    diff = pressure.contrasts(summary)
    assert tuple(diff) == protocol.PRESSURE
    assert diff["rotate"] == 0.
    assert summary["native50"]["false_positive"]["n"] == int((y != 0).sum())
    assert np.all(extra["native50_atoms"].sum((1, 2)) == 128)
    assert np.all(extra["native50_first_atoms"].sum((1, 2)) == 64)
    votes = pressure.probabilities(raw) >= .50
    for i in range(len(y)):
        count = np.zeros((4, 8), int)
        passed = np.zeros(4, int)
        for j in range(64):
            a, b, c = map(int, votes[i, j])
            count[y[i, j], a+2*b+4*c] += 1
            passed[y[i, j]] += int(a+b+c >= (2 if coin[i, j] == 0 else 3))
        np.testing.assert_array_equal(extra["native50_first_atoms"][i], count)
        np.testing.assert_array_equal(extra["native50_first_admitted"][i], passed)
    for name in ("native50", "rotated70"):
        curve = np.array(summary[name]["curve"])
        assert curve[0, 1] == pytest.approx((y == 0).mean())
        assert np.all(np.diff(curve[:, 2]) >= -1e-15)
        assert (curve[:, 2] <= curve[:, 3]+1e-15).all()
        a, q, w, _ = curve[-1]
        assert w >= a-q-1e-12 and w <= min(a, 1-q)+1e-12
        assert np.isfinite(extra[name+"_independent"]).all()
    assert summary["native"]["rank"][0][1] == pytest.approx((y == 0).mean())
    empty = pressure.contrasts(pressure.conditions(raw, raw, coin, y*0)[0])
    assert all(empty[name] is None for name in ("within", "correlation", "shared"))


def test_pooled_gap_can_hide_mostly_wrong_teaching():
    a, q, w = binary_law(.01, .02, .0015, 64)
    assert a > .02 and q > .01 and abs(a-q) < .10 and w < .10
    assert w/a > .88
