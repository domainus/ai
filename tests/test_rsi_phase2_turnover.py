"""Fabricated draw indicators. No programs, prompts, or labels are read."""

from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import combinations, product
from math import exp, log

import numpy as np
import pytest

from research.llm_rsi.phase2 import turnover as t


def splits(m, k):
    for a in combinations(range(m), k):
        for b in combinations(sorted(set(range(m))-set(a)), k):
            yield list(a), list(b)


def test_independent_retest_as_exhaustive_disjoint_sets():
    for m in range(2, 7):
        for k in range(1, m//2+1):
            pairs = list(splits(m, k))
            for a, b in product(range(m+1), repeat=2):
                for c in range(max(a+b-m, 0), min(a, b)+1):
                    left = set(range(a))
                    right = set(range(a-c, a-c+b))
                    same = sum(bool(left.intersection(i)) and bool(right.intersection(i))
                               for i, _ in pairs)
                    independent = sum(bool(left.intersection(i)) and bool(right.intersection(j))
                                      for i, j in pairs)
                    assert t.products(m, k, a, b, c) == (F(same, len(pairs)), F(independent, len(pairs)))
    for args in [(5, 3, 2, 4, 1), (6, 2, 4, 3, 0), (6, 2, 0, 0, 1)]:
        with pytest.raises(ValueError):
            t.products(*args)


def test_paired_moments_against_partition_enumeration():
    rng = np.random.default_rng(7712)
    rows = rng.random((3, 9, 6)) < .3
    initial, early, late = rows
    for k in (1, 2, 3):
        values = dict(total=[], retained=[], new=[])
        for l, r in splits(6, k):
            seen = initial[:, l].any(1)
            diff = early[:, r].any(1).astype(int)-late[:, r].any(1)
            values["total"].extend(diff.tolist())
            values["retained"].extend((diff*seen).tolist())
            values["new"].extend((diff*~seen).tolist())
        for name, (first, second) in t.moments(*rows, k).items():
            z = values[name]
            assert first == F(sum(z), len(z))
            assert second == F(sum(x*x for x in z), len(z))
    with pytest.raises(ValueError):
        t.coincidence(initial, late.T, 1)


def test_coupled_turnover_and_sampling_noise_are_different():
    x = np.array([[True, False]])
    y = ~x
    item = t.turnover(x, x, 1)
    assert item["paired_gain"] == item["paired_loss"] == item["squared_shift"] == 0
    assert item["independent_gain"] == item["independent_loss"] == item["old_self_loss"] == F(1, 2)
    assert t.turnover(x, y, 1)["squared_shift"] == -1
    # Four equiprobable two-draw traces of an unchanged fair solver with shared coins.
    cells = np.array(list(product([True, False], repeat=2)))
    assert t.turnover(cells, cells, 1)["independent_loss"] == F(1, 4)


def test_interval_duality_and_directed_rounding():
    with localcontext() as ctx:
        ctx.prec = 180
        def dec(x):
            return Decimal(x.numerator)/Decimal(x.denominator)
        for rate in t.PRICES:
            gain, loss = t.prices(rate)
            assert dec(gain) <= (1+dec(rate)).ln()
            assert dec(loss) <= (1-dec(rate)).ln()
        for x in (F(1, 3), -F(1, 3), F(0), F(2)**-1080):
            assert t.outward(x) <= x
    for a, b in ((0, 0), (1, 0), (2, 5), (5, 5), (10, 0)):
        d, s = F(a-b, 10), F(a+b, 10)
        r = t.interval(d, s, 1536)
        reverse = t.interval(-d, s, 1536)
        assert r["lower"] == -reverse["upper"] <= d <= r["upper"] == -reverse["lower"]
        assert not r["empty"]
        fee = 14*log(2)/1536
        assert all(r["lower"] >= (a*log(1+x)/10+b*log(1-x)/10-fee)/float(x)-1e-12
                   for x in t.PRICES)
    with pytest.raises(ValueError):
        t.interval(F(1), F(1, 2), 10)


def test_partition_betting_bound_with_cross_model_dependence():
    # Four iid columns. The three indicators are arbitrary functions of the SAME coin.
    rate = F(3, 4)
    for kind in ("retained", "new", "total"):
        for flip in (-1, 1):
            bound = 0.
            for pattern in product([False, True], repeat=4):
                coin = np.array([pattern])
                z, s = t.moments(coin, ~coin, coin, 1)[kind]
                mu = 0  # fair coin on the right, independent of the left
                blocks = 4 if kind == "total" else 2
                value = ((s+flip*z)*log(1+rate)+(s-flip*z)*log(1-rate))/2-rate*flip*mu
                bound += exp(blocks*value)/16
            assert 0 < bound <= 1+1e-13


def test_registered_secondary_conjunction():
    names = ["initial", *[f"early/{g}" for g in range(1, 6)], *t.ARMS[1:]]
    x = np.zeros((16, len(names), 96, 128), bool)
    x[:, 0, :48] = True
    x[:, 5] = True
    result = t.calculate(names, x)
    assert result["prediction"] == "SUPPORTED"
    assert len(result["visits"]) == 20 and len(result["effects"]) == 48
    assert result["effects"]["recent/5/retained/pass64"]["blocks"] == 1536
    assert result["effects"]["initial/new/pass64"]["mean"] == .5


def test_favorable_resolution_at_64_tries():
    low, high = F(10050, 10**6), F(10051, 10**6)
    assert not t.interval(low, low, 1536)["positive"]
    assert t.interval(high, high, 1536)["positive"]
    assert not t.interval(F(37369, 10**6), F(1, 10), 1536)["positive"]
    assert t.interval(F(37370, 10**6), F(1, 10), 1536)["positive"]
