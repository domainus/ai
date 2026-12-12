"""Public examples and independent exact comparisons, with no study draws."""

from fractions import Fraction as Q
from itertools import combinations, product
import json
from math import comb, prod
from pathlib import Path

import numpy as np
import pytest

from research.llm_rsi.aliases.law import live_sets
from research.llm_rsi.cadence import finite, law, trial


def test_profiles_edges_and_exact_switch():
    here = Path(law.__file__).parent
    assert json.loads((here/"certificate.json").read_text()) == law.certificate()
    cut = Q(5977492, 1625445)
    assert law.critical() == cut
    for delta in (Q(-1, 10**30), 0, Q(1, 10**30)):
        c = cut+delta
        rows = list(law.menu(law.WIDTH, (7-c, c), law.POWERS, law.RATES))
        assert len(rows) == 1+(delta < 0)
    with pytest.raises(TypeError):
        list(law.menu((1,), (2,), (1,), ((.5,), (1,))))
    with pytest.raises(ValueError):
        list(law.menu((1, 1), (2, 2), (1, 2), ((Q(3, 4), 1), (1, Q(1, 2)))))
    for m, n in product(range(1, 5), range(1, 5)):
        rows = law.profiles((1,)*m, (2*m,)*m, tuple(range(1, 2*m, 2)), [(1,)*m]*n)
        assert sum(1 for _ in rows) == (m+1)**n-m**n


def test_critical_strictness_and_reduction_to_bounded_counts():
    for c, n in product((1, 2, 10, Q(4, 3)), (1, 3, 8)):
        rates = (0, Q(1, 2), Q(1, 2), Q(3, 4), 1)
        outcomes = law.profiles((n,), (c,), (1,), [(x,) for x in rates])
        assert {(w[0], tuple(i for i, (g, _) in enumerate(p) if g)) for w, p in outcomes} == set(
            live_sets(rates, n, c))
    # a=1 for the omitted small phase would still generate infinitely many events.
    assert law.choices(Q(2), (1, 1), (1, 3), (1, 1)) == [((0, 1), 0)]
    # d=3 precludes omitting the large phase. A zero-rate type never contributes.
    assert law.choices(Q(3), (2, 1), (1, 3), (1, 1)) == [((0, 1), 0), ((1,), 2)]
    assert law.choices(Q(3), (2, 1), (1, 3), (0, 0)) == [((), 3)]


def test_all_subsets_against_margin_including_periodic_channels():
    for widths, pressure, powers in product(((1, 2, 1), (3, 4, 5)),
                                            product((1, 3, 7), repeat=3),
                                            ((1, 1, 2), (3, 1, 2), (Q(3, 2), 2, 1))):
        rates = ((0, 0, 0), (Q(1, 4), Q(1, 2), Q(1, 3)),
                 (Q(1, 3), Q(3, 4), Q(1, 2)), (1, 1, Q(2, 3)))
        args = widths, pressure, powers, rates
        for r in rates[1:]:
            prob = [Q(1)-(1-z)**n for z, n in zip(r, widths)]
            d = sum(c*q for c, q in zip(pressure, prob))/3
            coeff = tuple(c*q/(3*z) for c, q, z in zip(pressure, prob, r))
            expected = []
            for s in rates[1:]:
                rows = set()
                for size in range(4):
                    for G in combinations(range(3), size):
                        a = d-sum(pressure[j]*s[j]*prob[j]/(3*r[j]) for j in G)
                        if (a >= 0 and all((x > a) == (h in G) and x != a for h, x in enumerate(powers))):
                            rows.add((G, a))
                assert rows == set(law.choices(d, coeff, powers, s))
                expected.append(rows)
            if r != rates[-1]:
                assert (law.margin(*args, r) > 0) == all(expected)


def test_tagged_martingale_and_variance_by_multinomial_expansion():
    for width, t, b, c, active in product((1, 3, 8), (1, 7), (1, 2, 5), (1, Q(7, 2)), (0, 1)):
        p, x, R, s, f = Q(3, 8), Q(1, 8), Q(2, 7), Q(3, 4), Q(1, 3)
        z = p*s+(1-p)*f
        series = sum((1-z)**j for j in range(width))
        yes, no = p*s*series, (1-p)*f*series
        avg = second = 0
        for u in range(b+1):
            for v in range(b+1-u):
                chance = comb(b, u)*comb(b-u, v)*yes**u*no**v*(1-yes-no)**(b-u-v)
                nx = (t*x+c*active*x*u/(p*b))/(t+c*Q(u+v, b))
                nr = R*(t+c*active*s*series)/(t+c*Q(u+v, b))
                avg += chance*nx/nr
                second += chance*(nx/nr-x/R)**2
        assert avg == x/R and second <= c*c*active*width*x/(b*t*t*R*R)


def exact_tree(p, steps, t=1):
    if not steps:
        return p, int(20*p < 1)
    b, c = steps[0]
    z = (4+p)/20
    factor = (1-(1-z)**8)/z
    pos, neg = p*factor/4, (1-p)*factor/5
    mean = low = 0
    for choices in product((-1, 0, 1), repeat=b):
        weight = prod({1: pos, -1: neg, 0: 1-pos-neg}[y] for y in choices)
        x = (t*b*p+c*choices.count(1))/(t*b+c*sum(abs(y) for y in choices))
        v, u = exact_tree(x, steps[1:], t+1)
        mean += weight*v
        low += weight*u
    return mean, low


def test_outward_grid_and_counterfactual():
    for steps in (((2, 1), (1, 6)), ((1, 6), (2, Q(7, 2))), ((2, Q(7, 2)),)*2):
        grid = 32
        a = finite.table(steps, grid)
        for j in range(grid+1):
            point = exact_tree(Q(j, grid), steps)
            for r in range(2):
                assert int(a[2*r, j]) <= point[r]*finite.UNITS <= finite.UNITS-int(a[2*r+1, j])
    actual = json.loads(trial.FORECAST.read_text())
    coarse = finite.predict(256)
    assert actual["precision_pass"] and actual["margin_pass"]
    for k, row in actual["intervals"].items():
        for name, (x, y) in row.items():
            left, right = coarse["intervals"][k][name]
            assert x <= right and left <= y


def test_independent_slate_frequency_and_exact_count_replay():
    # Unregistered generator and probabilities for this test only.
    rng = np.random.default_rng(271828)
    p = 3/16
    good = rng.random((50000, 8)) < p
    score = rng.random(good.shape) < np.where(good, .25, .2)
    z = .2+.05*p
    passed = score.any(-1)
    right = good[np.arange(len(good)), score.argmax(-1)] & passed
    assert abs(passed.mean()-(1-(1-z)**8)) < .01
    assert abs(right.sum()/passed.sum()-.25*p/z) < .012
    for case in finite.CASES:
        steps = finite.schedule(*case)
        assert [sum(b for b, _ in steps[j:j+2]) for j in (0, 2, 4)] == [12, 24, 44]
        counts, a, b = trial.follow(steps, 19, stream=rng)
        _, old, den = trial.follow(steps, 19, counts=counts)
        np.testing.assert_array_equal(a, old)
        np.testing.assert_array_equal(b, den)
        for i, pairs in enumerate(counts.tolist()):
            p0 = Q(1, 8)
            for t, ((k, u), (size, c)) in enumerate(zip(pairs, steps), 1):
                p0 = (t*size*p0+c*u)/(t*size+c*k)
            assert p0 == Q(int(a[i]), int(b[i]))
        counts[0, 0, 0] = 222
        with pytest.raises(ValueError):
            trial.follow(steps, 19, counts=counts)


def test_threshold_atom_is_not_low():
    counts = np.array([[(0, 0), (4, 0), (0, 0), (3, 0), (0, 0), (0, 0)]], np.uint8)
    _, a, b = trial.follow(finite.schedule("weight", "small"), 1, counts=counts)
    assert 20*a[0] == b[0]
    assert trial.stats(a, b, {k: [0, 1] for k in ("mean", "low")})["low"] == 0.


def test_weighting_can_reverse_under_unequal_widths():
    rates = law.RATES
    def risk(c):
        return law.margin((1, 8), (6-c, c), (1, 2), rates, rates[0])
    assert risk(3) == Q(-176429, 390625)
    assert risk(5) == Q(14107, 78125)
    assert risk(Q(546875, 123482)) == 0
    assert [law.margin((n, n), law.EQUAL, (3, 3), rates, rates[0]) > 0
            for n in (1, 8, 16)] == [False, False, True]
