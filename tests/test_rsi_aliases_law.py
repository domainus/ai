"""Exact tests for type survival, stopped normalizations and alias noise."""

from fractions import Fraction as F
from itertools import combinations, product
import json
from math import comb, prod
from pathlib import Path

import numpy as np
import pytest

from research.llm_rsi.aliases import law, trial


def test_exact_classifier_and_critical_ties():
    assert law.certificate() == json.loads(Path(law.__file__).with_name("certificate.json").read_text())
    with pytest.raises(TypeError):
        law.live_sets((.5, .25), 54, 2)
    assert law.exponents(F(1, 2), F(1, 4), 54, 2)[1] == 1-F(1, 2**54)
    assert (F(1, 2), (0, 1)) in law.live_sets((F(1, 2), F(1, 4)), 54, 2)
    for rates, n, c in product(((F(9, 10), F(4, 5), F(81, 100), 0),
                                (F(1,5), F(1,5), F(1,8)), (1, 1, F(1, 3))),
                               (1, 3, 5), (1, 2, 10, F(125, 61))):
        expected = set()
        for size in range(1, len(rates)+1):
            for members in combinations(range(len(rates)), size):
                r = max(rates[i] for i in members)
                if not r:
                    continue
                d = c*(1-(1-r)**n)
                if d <= 1:
                    ok = set(members) == {i for i, s in enumerate(rates) if s}
                else:
                    ok = d*(r-min(rates[i] for i in members)) < r
                if ok:
                    expected.add((r, members))
        assert set(law.live_sets(rates, n, c)) == expected


def test_martingale_and_forced_tier_means():
    for b, n, t, c, r, s in product((1, 3), (1, 4), (1, 11), (1, 10),
                                   (F(1, 4), F(9, 10)), (0, F(1, 4), F(4, 5))):
        w, x = F(2, 7), F(1, 5)
        z = w*s+(1-w)*r
        series = sum((1-z)**j for j in range(n))
        prob = (1-z)**n, w*s*series, (1-w)*r*series
        R, mean, var, forced = F(3, 7), 0, 0, 0
        for order in product(range(3), repeat=b):
            p = prod(prob[i] for i in order)
            k, j = b-order.count(0), order.count(1)
            nxt = (t*b*w+c*j)/(t*b+c*k)
            scale = R*t*b/(t*b+c*k)*(1+c*s*series/t)
            value = nxt/scale
            mean += p*value
            var += p*(value-w/R)**2
            if j:
                assert (t+1)*nxt-t*w >= -(1+c)*w+c*(t+1)/(b*(t+c))
            share = ((1-x)*t*b*w+c*j)/((1-x)*t*b+c*k)
            forced += p*share
            assert (share-w)**2 <= c*c*(F(j, b)+w*w)/(t*(1-x))**2
        assert mean == w/R
        assert var <= c*c*n*(w/R)/(t*t*R)
        assert forced >= w*(1-c*max(0, z-s)*series/(t*(1-x)))


def test_alias_increment_and_product():
    for k, pseudo, lam, w in product((0, 1, 2, 5, 23), (F(1, 100), F(2)),
                                      (0, F(1, 2), 1), (0, F(1, 5), F(1, 2), 1)):
        h = 0
        for x in range(k+1):
            chance = comb(k,x)*w**x*(1-w)**(k-x)
            after = w+lam*(x-k*w)/(pseudo+k)
            assert 0 <= after <= 1
            h += 4*after*(1-after)*chance
        assert h == 4*w*(1-w)*(1-lam**2*k/(pseudo+k)**2)
    for c, t in product((1, 2, 10), range(1, 9)):
        all_paths = [law.word(j, c, t) for j in range(2**t)]
        assert sum(p for p, _ in all_paths) == 1
        h, single = law.predicted(c, t)
        assert h == sum(p*z for p, z in all_paths)
        assert single == all_paths[0][0]+all_paths[-1][0]


def test_paired_word_trials(monkeypatch):
    assert np.array_equal(trial.simulate(5), trial.simulate(10)[:5])
    monkeypatch.setattr(trial, "TRIALS", 64)
    with pytest.raises(ValueError):
        trial.analyze(np.full((64, 2), 32, np.uint8))
    assert not trial.analyze(np.zeros((64, 2), np.uint8))["pass"]


def test_scalar_validation():
    with pytest.raises(TypeError):
        law.word(0, 1.)
    for bad in (0, -1, F(3, 2), True):
        with pytest.raises(ValueError):
            law.predicted(bad)
        with pytest.raises(ValueError):
            law.predicted(1, bad)
        with pytest.raises(ValueError):
            law.word(0, 1, bad)
