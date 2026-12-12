"""Tests with explicit independent and copied panels. No tasks, models or hidden data."""

from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path

import pytest

from research.llm_rsi.admission import boundary, law
from research.llm_rsi.law import project, winner
from research.llm_rsi.records import load


def exhaustive(grades, m, rho, rule):
    total = 0
    for events in product(range(3), repeat=m):
        mass = (1-rho)*prod(grades[x] for x in events)
        if len(set(events)) == 1:
            mass += rho*grades[events[0]]
        total += mass*rule[events.count(1)]
    return total


def test_conditional_mixture_under_drift():
    for d in (F(1, 8), F(7, 24), F(3, 8)):
        for copy in (F(0), F(1, 20), F(1)):
            good = (F(1, 16), F(29, 32), F(1, 32))
            bad = (1-d-F(1, 8), F(1, 8), d)
            v = law.make_channel(5, 4, copy)
            assert exhaustive(good, 5, copy, [0, 0, 0, 0, 1, 1]) == v.a
            assert exhaustive(bad, 5, copy, [0, 0, 0, 0, 1, 1]) == v.f
    with pytest.raises(ValueError):
        law.probability(F(1, 8), 5, 0, 1)
    with pytest.raises(ValueError):
        law.make_channel(5, 4, F(101, 100))


def test_gap_extrema_and_sensitivity_to_common_errors():
    for v in (law.make_channel(5, 4), law.make_channel(5, 4, law.SHARED),
              law.make_channel(25, 14, law.SHARED, law.TIE)):
        gaps = []
        for n, p in product((1, 2, 8, 64), map(lambda x: F(x, 20), range(21))):
            r = 1-p*v.a-(1-p)*v.f
            q = p*v.a*sum(r**j for j in range(n)) + p*(1-v.a)*r**(n-1)
            assert winner(p, n, v) == (q, 1-r**n)
            gaps.append(abs(1-r**n-q))
        assert max(gaps) == law.worst_gap(v)
    assert law.worst_gap(law.make_channel(5, 4, F(4, 1000))) < law.DELTA
    assert law.worst_gap(law.make_channel(5, 4, F(5, 1000))) > law.DELTA


def test_published_rational_witnesses_and_duals():
    path = Path(boundary.__file__).with_name("brackets.json")
    profile = boundary.profile()
    assert profile == load(path)
    assert F(profile["power_upper_4"]) < F(9, 10)
    assert F(profile["shared_fn_lower_24"]) > F(1, 10)
    assert F(profile["robust_fp_25"])*64 < F(1, 10)
    last = 0
    for row in profile["brackets"]:
        m = row["calls"]
        rule = [F(i in row["accept_counts"]) for i in range(m+1)]
        for i, value in row["coin"].items():
            rule[int(i)] = F(value)
        lo, hi = F(row["feasible"]), F(row["excluded"])
        assert 0 < hi-lo <= F(1, 10**10) and lo > last
        assert F(row["power_bound"]) < F(9, 10)
        for rho in (0, lo/2, lo):
            a, f = boundary.rates(rule, rho)
            assert 1-a <= law.DELTA and (1-f)**64 >= 1-law.DELTA
        last = hi


def test_selection_tradeoff_and_damped_projection():
    short = law.make_channel(5, 4, law.SHARED)
    robust = law.make_channel(25, 14, law.SHARED, law.TIE)
    for key, interval in boundary.tradeoff().items():
        n = int(key)
        for i, p in enumerate(map(F, interval)):
            assert (winner(p, n, robust)[0] > winner(p, n, short)[0]) == bool(i)
    for n, p in product((2, 8, 10, 16, 64), (F(1, 1000), F(1, 2), F(999, 1000))):
        q = winner(p, n, robust)[0]
        if n >= 10:
            assert q > winner(p, n, short)[0]
        c = 1-law.DELTA-boundary.B_HI
        for alpha, beta, exposed in product([0, F(10, 13), 1], [F(0), F(1, 2), F(100)], [0, F(1, 3), 1]):
            new = (1-exposed)*p + exposed*project(p, q, alpha, beta)
            h = exposed/(1+beta)
            assert (1-h) <= (1-new)/(1-p) <= 1-h*c*p
