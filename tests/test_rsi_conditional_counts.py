"""Pressure-test the integer law and public forecasts on disposable streams."""

from fractions import Fraction as Q
from math import ceil, floor

import numpy as np
import pytest

from research.llm_rsi.conditional import credit, forecast, law
from research.llm_rsi.parity.lottery import weights
from research.llm_rsi.policy import rng
from research.llm_rsi.records import load


def test_every_exact_ticket_cut():
    yes, no = np.tril_indices(185)
    yes -= no
    for rule in ("down", "symmetric"):
        cuts = credit.thresholds(yes, no, rule == "symmetric")
        for n, m, a, b, c, x, y, d in zip(yes, no, *cuts, strict=True):
            n, m, a, b, c, x, y, d = map(int, (n, m, a, b, c, x, y, d))
            assert 0 <= x <= y <= d and d > 0
            exact = {}
            for delta, k in ((a, x), (b, y-x), (c, d-y)):
                value = n-m+2*delta
                if k:
                    exact[value] = exact.get(value, 0)+Q(k, d)
            assert exact == law.credit(rule, n, m)


def test_previsit_switch_equality_and_reflection():
    counts = np.full((256, 8), 8)
    x = np.zeros_like(counts)
    x[:128, 0] = 104
    x[128:, 0] = 105
    def sample(rule):
        return credit.draw(rule, counts, counts, rng("direction-demo"), x)[0]
    down, up, switch = map(sample, ("down", "up", "switch"))
    assert np.array_equal(up, -down)
    assert np.array_equal(switch[:128], up[:128])
    assert np.array_equal(switch[128:, 0], down[128:, 0])
    assert np.array_equal(switch[:, 1:], up[:, 1:])
    with pytest.raises(ValueError):
        credit.draw("switch", counts, counts, rng("invalid"))


def test_probability_cut_and_all_arms():
    scores = rng("edge-demo").integers(-300, 300, size=(512, 8))
    truth = np.arange(512)%8
    w = forecast.POWER[scores.max(-1, keepdims=True)-scores]
    for x in (w, np.zeros_like(w)):
        below = forecast.below_one_percent(scores, x, truth)
        for row, i, b in zip(scores, truth, below, strict=True):
            exact = weights(row)
            assert bool(b) == (100*exact[i] < sum(exact))
    for arm in forecast.ARMS:
        f = forecast.simulate(arm, 176, 64, rng("test-counts", arm))
        record = forecast.outcomes(f, 176, arm)
        assert 0 <= record["mass"] <= record["hit64"] <= 1
        f["score"][0, 0] += 1
        with pytest.raises(ArithmeticError):
            forecast.outcomes(f, 176, arm)


def test_locked_bands_force_some_tail_damage():
    cells = load(forecast.HERE/"forecast.json")["cells"]
    affected = []
    for b in (176, 184):
        down, up = (cells[f"{rule}_{b}"] for rule in ("down", "up"))
        n = down["size"]
        tol = forecast.tolerance(n)
        affected.append((ceil(n*(down["tail"]-tol)), floor(n*(up["tail"]+tol))))
    assert affected == [(84, 83), (92, 86)]
