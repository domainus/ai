"""Independent small trees and rational boundaries for the signed evidence law."""

from fractions import Fraction as Q
from functools import cache
from itertools import product
import json
from math import comb
from pathlib import Path

import numpy as np
import pytest

from research.llm_rsi.signed import bound, walk


HERE = Path(bound.__file__).parent


def test_rotation_sign_switch_and_marginals():
    for shift in (Q(0), Q(3, 7)-Q(1, 10**20), Q(3, 7), Q(3, 7)+Q(1, 10**20), Q(1)):
        for wrong in range(8):
            rate = sum((shift/8+(1-shift)*(r == 0))*Q(25 if (r+wrong) % 8 == 0 else 1, 32)
                       for r in range(8))
            assert rate == (1+3*shift if wrong else 25-21*shift)/32
            assert (rate > Q(1, 2)) == (wrong == 0 and shift < Q(3, 7))
            if shift == 1:
                assert rate == Q(1, 8)


def test_critical_walk_against_type_and_grade_enumeration():
    cells = walk.forecast((1, 3, 6))
    cases = [Q(), Q(), Q()]

    def visit(t, yes, no, n_other, lost, mass):
        if t == 6:
            for i, x in enumerate((yes > no, lost, Q(n_other, t))):
                cases[i] += mass*x
            return
        p = Q(2)**yes/(Q(2)**yes+Q(2)**no)
        for other, sign in product((False, True), (1, -1)):
            u, v = yes+sign*(not other), no+sign*other
            rate = Q(1, 4) if other else Q(1, 2)
            prob = (1-p if other else p)*(rate if sign == 1 else 1-rate)
            visit(t+1, u, v, n_other+other, lost or (yes > no and u <= v), mass*prob)

    visit(0, 0, 0, 0, False, Q(1))
    for metric, q in zip(("positive", "lost", "other"), cases, strict=True):
        lo, hi = cells["6"][metric]
        assert lo <= q*walk.UNITS <= hi
    assert cells["1"]["positive"][0] == walk.UNITS*5//8
    assert walk.certificate() == json.loads((HERE/"walk.json").read_text())


def test_fair_stack_reflection_and_ordering():
    for n in range(1, 11):
        endpoints = []
        heights = []
        maxima = []
        for signs in product((-1, 1), repeat=n):
            path = np.cumsum((0,)+signs)
            endpoints.append(path[-1])
            heights.append(path[-1]-path.min())
            maxima.append(path.max())
        assert sorted(heights) == sorted(maxima)
        for h in range(1, n+1):
            assert sum(x >= h for x in maxima) == sum(int(x >= h)+int(x > h) for x in endpoints)
    # Conditional excursion crossing probability via the harmonic equation.
    for h in (2, 8, 21):
        f = [Q(x+1, h+1) for x in range(-1, h+1)]
        assert f[0] == 0 and f[-1] == 1
        assert all(2*b == a+c for a, b, c in zip(f, f[1:], f[2:]))


def rational_game(batch, margins):
    """Unrounded adversarial recursion using singleton bins and exact Fractions."""
    @cache
    def visit(t, gap):
        if t and gap < margins[t-1]:
            return Q(1)
        if t == len(margins):
            return Q(0)
        limit = Q(64, 65)**(margins[t-1] if t else 0)
        relative = Q(64, 65)**gap
        low = (1+relative)/(1+relative+6*limit)
        @cache
        def sub(remaining, x):
            if not remaining:
                return visit(t+1, x)
            up, stay, down = [sub(remaining-1, x+s) for s in (1, 0, -1)]
            return max(q*(a*up+(1-a)*down)+(1-q)*stay
                       for q in (low, 1) for a in (Q(7, 8), 1))
        return sub(batch, gap)
    return visit(0, 0)


def test_interval_relaxation_against_small_rational_adversary():
    for batch, margins in ((1, (0,)), (1, (0, 0, 1)), (2, (0, 1)), (4, (0, 0, 1)), (6, (0, 1, 2))):
        exact = rational_game(batch, margins)
        for mesh in (1, 2, 4, 8):
            result = Q(bound.failure(batch, margins, mesh), bound.SCALE)
            assert exact <= result <= 1
            if mesh == 1:
                assert result-exact < Q(1, 1000)
    assert bound.failure(1, (3, 4)) == bound.SCALE
    for args in ((0, (1,)), (1, ()), (1, (-1,)), (1, (0,), 0)):
        with pytest.raises(ValueError):
            bound.failure(*args)


def test_direct_pair_event_given_two_batches():
    # First batch of two queries. Sum all outcomes and their second-batch pair transition.
    p, scale = Q(7, 8), Q(65, 64)
    risk = Q()
    for first, second in product(product(range(8), (-1, 1)), repeat=2):
        scores, mass = [0]*8, Q(1, 64)
        for i, sign in (first, second):
            scores[i] += sign
            mass *= p if (i == 0) == (sign == 1) else 1-p
        if scores[1] > scores[0]:
            risk += mass
        elif scores[0] >= max(scores):
            weights = [scale**x for x in scores]
            prob = sum(weights[:2])/sum(weights)
            single = {-1: prob*(1-p), 0: 1-prob, 1: prob*p}
            for i, j in product(single, repeat=2):
                if scores[0]-scores[1]+i+j < 1:
                    risk += mass*single[i]*single[j]
    assert 0 < risk <= rational_game(2, (0, 1)) <= Q(bound.failure(2, (0, 1)), bound.SCALE)


def test_bound_rounding_and_committed_values():
    for lo in (0, 3, 44, 121, 132):
        for hi in (lo, lo+1, lo+8, 920):
            u = 1+Q(64, 65)**hi
            true = u/(u+6*Q(64, 65)**lo)
            floor = bound.rate_floor(hi, lo)
            assert floor <= true*bound.COINS < floor+1
    ones = np.full((2, 7), bound.SCALE, dtype=np.int64)
    assert (bound.step(ones, np.array([[0], [bound.COINS]], dtype=np.int64)) == bound.SCALE).all()
    result = bound.certificate()
    assert result == json.loads((HERE/"bound.json").read_text())
    assert Q(result["union_upper"]) < Q(1, 200)
    assert bound.COINS*bound.SCALE+bound.COINS-1 < 2**63
    for b, row in result["cells"].items():
        # Uniform only at the first batch. All first-visit failures are included.
        size, floor = int(b), row["margins"][0]
        p = sum(Q(comb(size, k)*3**(size-k), 4**size) *
                sum(Q(comb(k, j)*7**j, 8**k) for j in range(min(k+1, (k+floor+1)//2)))
                for k in range(size+1))
        assert 0 < p <= Q(row["risk_units"], bound.SCALE)


def first_miss(false_points, batch=176, barrier=3):
    # With probability 1/4 we drew truth or this rival. Conditional on such a draw,
    # the up probability is (28 + 32 - false_points)/64.
    up = 60-false_points
    return Q(sum(comb(batch, k)*192**(batch-k)*
                 sum(comb(k, j)*up**j*(64-up)**(k-j)
                     for j in range(min(k+1, (k+barrier+1)//2)))
                 for k in range(batch+1)), 256**batch)


def test_shared_shift_breaks_the_certificate_despite_equal_marginals():
    assert Q(25+7, 8*32) == Q(1, 8)
    assert Q(25**2+7, 32*(25+7)) == Q(79, 128)
    independent = first_miss(4)
    shared = (first_miss(25)+7*first_miss(1))/8
    assert independent < Q(1, 10**6)
    assert Q(5, 100) < shared < Q(6, 100)
