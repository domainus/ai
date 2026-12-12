"""Enumerate alternative error assignments and first-admission outcomes. No exam data."""

from fractions import Fraction as F
from itertools import combinations_with_replacement, permutations, product
from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase2 import coupling as c

RULE = (0, 0, F(1, 3), 1)


def ordered(rows, valid, n):
    """Integrate each ordered subset directly, including the fallback."""
    a = q = w = F(0)
    total = 0
    for sequence in permutations(range(len(rows)), n):
        total += 1
        survival = F(1)
        for i in sequence:
            admission = survival*RULE[rows[i].bit_count()]
            a += admission
            if i < valid:
                q += admission
            else:
                w += admission
            survival -= admission
        q += survival*(sequence[0] < valid)
    return a/total, q/total, w/total


def histogram(patterns):
    return [patterns.count(i) for i in range(8)]


def margins(bits):
    return tuple(sum(bool(x & bit) for x in bits) for bit in (1, 2, 4))


def test_all_small_assignments_attain_bounds():
    # Group by labeled column counts, then enumerate the complete attainable set.
    for m in range(1, 5):
        for v in range(m+1):
            for n in range(1, m+1):
                observed, expected = {}, {}
                for yes, no in product(combinations_with_replacement(range(8), v),
                                       combinations_with_replacement(range(8), m-v)):
                    key = margins(yes), margins(no)
                    bounds = c.extrema(n, histogram(yes), histogram(no), (yes.count(7), no.count(7)))
                    row = ordered(yes+no, v, n)
                    assert tuple(F(x, c.scale(m, n)) for x in bounds[:3]) == row
                    observed.setdefault(key, []).append(row)
                    endpoints = tuple(F(x, c.scale(m, n)) for x in bounds[3:9])
                    assert expected.setdefault(key, endpoints) == endpoints
                for key, items in observed.items():
                    actual = tuple(v for col in zip(*items, strict=True) for v in (min(col), max(col)))
                    assert actual == expected[key]


def test_response_shape_is_sharp_even_at_large_width():
    assert F(comb(256, 64), comb(512, 64)) > F(1, 3)**64
    assert c.population([1, F(1, 2), F(1, 2)], (0, 0, F(1, 2), 1)) == (F(1, 2), F(1, 2))
    with pytest.raises(ValueError):
        c.population([1, F(1, 2), F(1, 2)], (0, 0, F(2, 3), 1))
    with pytest.raises(ValueError):
        c.profiles([0, 0, 0, 1, 0, 0, 0, -1])
    with pytest.raises(ValueError, match="admissions"):
        c.extrema(1, histogram([]), histogram([7]), (0, 0))


def test_a_shared_coin_reverses_the_bound():
    def wrong(rows):
        answer = 0
        for coin, order in product(range(3), permutations(range(3))):
            chosen = next((i for i in order if rows[i].bit_count() >= 2+(coin != 0)), None)
            answer += chosen == 2
        return F(answer, 18)
    assert margins([6, 5]) == margins([7, 4])
    assert wrong([6, 5, 6]) == F(1, 9) < wrong([7, 4, 6]) == F(1, 6)
    assert ordered([6, 5, 6], 2, 3)[2] > ordered([7, 4, 6], 2, 3)[2]


def test_population_constructions_from_uniform_grid():
    for q in range(1, 7):
        for raw in combinations_with_replacement(range(6), q):
            v = [F(i, 5) for i in raw]
            coeffs = tuple(F(i*i, q*q) for i in range(q+1))
            lo, hi = c.population(v, coeffs)
            cuts = np.r_[0, np.cumsum(raw)]
            balanced = np.diff((cuts[None]+np.arange(5)[:, None])//5)
            nested = (np.arange(5)[:, None] < np.array(raw)).astype(int)
            for x, endpoint in ((balanced, lo), (nested, hi)):
                assert tuple(x.sum(0)) == raw
                assert sum(coeffs[n] for n in x.sum(1))/5 == endpoint
            assert lo <= hi
            if q == 3:
                trial = c.population(v, RULE)
                s = sum(v)
                assert trial == (max(F(0), s-1, 2*s-3)/3, (v[1]+2*v[0])/3)


def test_uniform_conditions_and_critical_equalities():
    for n in (2, 8, 64):
        for f in (F(0), F(1, 1000), F(1, 3), F(1)):
            d = 1-(1-f)**n
            assert c.uniform([1]*3, [f]*3, RULE, n, d)
            if d:
                assert not c.uniform([1]*3, [f]*3, RULE, n, d*F(999, 1000))
                assert not c.uniform([0]*3, [f]*3, RULE, n, 1)
    assert c.uniform([1]*3, [F(1, 608)]*3, RULE, 64, F(1, 10))
    assert not c.uniform([1]*3, [F(1, 607)]*3, RULE, 64, F(1, 10))


def test_large_mixed_fixed_coin_risk_and_exact_forecast():
    stream = np.random.default_rng(901)
    for _ in range(16):
        n = int(stream.choice([1, 8, 64, 128]))
        m = 128
        valid = int(stream.integers(m+1))
        ok = stream.integers(8, size=valid).tolist()
        bad = stream.integers(8, size=m-valid).tolist()
        v, f = map(lambda x: x.count(7), (ok, bad))
        result = c.extrema(n, histogram(ok), histogram(bad), (v, f))
        p = 1-F(comb(m-v-f, n), comb(m, n))
        assert F(result[-1], c.scale(m, n)) == (p*f/(v+f) if v+f else 0)
    rows = {v: dict(W=x, W_min=10, W_max=11) for v, x in zip(c.VIEWS, (18, 10, 18, 10))}
    assert all(c.predictions(rows, rows, 100, 100).values())
    rows["native70"]["W"] = 18
    assert not c.predictions(rows, rows, 100, 100)["threshold"]
