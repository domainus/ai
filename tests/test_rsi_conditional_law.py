"""Exact small sign systems, variance certificates and rare direction changes."""

from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path

import pytest

from research.llm_rsi.conditional import certificate as cert, law, optimum
from research.llm_rsi.records import load


def test_rebuild_certificate():
    assert cert.certificate() == load(Path(cert.__file__).with_name("certificate.json"))


def test_extreme_laws_against_every_small_vertex():
    for r in range(1, 7):
        for d in {Q(0), Q(1, 32), Q(r), Q(r*r, 2), Q(r*r)}:
            down, symmetric, up = [law.skew(name, r, d) for name in law.RULES]
            assert down == {-k: v for k, v in up.items()}
            for f in (lambda y: y**3, lambda y: Q(65, 64)**(2*y)):
                def evaluate(w):
                    return sum(f(y)*p for y, p in w.items())
                low, high = evaluate(down), evaluate(up)
                assert low <= evaluate(symmetric) <= high
                # A vertex has at most three atoms. Include pairs as zero-mass triples.
                for x, y, z in combinations(range(-r, r+1), 3):
                    a = (d+y*z)/((x-y)*(x-z))
                    b = (-x*a-z*(1-a))/(y-z)
                    c = 1-a-b
                    if min(a, b, c) >= 0:
                        assert low <= a*f(x)+b*f(y)+c*f(z) <= high


def test_budget_endpoints_and_integer_interpolation():
    for b in range(1, 19):
        assert min(optimum.frontier(b, 1, 7).values()) == b%2
        for h in range(2, 9):
            fixed = b*b-4*max(k*(b-h*k) for k in range(b//2+1))
            assert min(optimum.frontier(b, h, 0).values()) == fixed
            assert min(optimum.frontier(b, h, h*b*b).values()) == h*(b*b+b%2)//2
            for x in (Q(b), Q(2*b-1, 2)):
                assert optimum.inverse(optimum.phi(x, h), h) == x


def test_reliability_tie_and_binding_slope():
    assert optimum.reliable(16, 2, 0, 32) == (-2, 8)
    floor = {s: Q(max(0, 32-s*s)) for s in range(-16, 17, 2)}
    assert optimum.upper(floor, Q(12)) == 8
    assert optimum.reliable(16, 2, 0, 40) == (Q(-5, 2), 10)
    assert optimum.reliable(16, 8, 0, 224) == (0, Q(248, 3))
    assert optimum.reliable(1, 2, 1, 2, 1) == (0, 1)


def test_cancellation_and_unattainable_floor():
    assert law.credit("down", 0, 0) == {0: 1}
    assert law.credit("up", 0, 8) == {-8: 1}
    assert law.distribution("down", 16) == {-16: Q(1, 9), 2: Q(8, 9)}
    with pytest.raises(ValueError):
        law.skew("symmetric", 2, Q(17, 4))
    with pytest.raises(ValueError):
        optimum.reliable(16, 8, 0, 225)
    with pytest.raises(ValueError):
        optimum.frontier(0, 8, 0)
    with pytest.raises(ValueError):
        optimum.totals(5, 4, 1, 3)


def test_asymmetric_budget_counterexample_and_guards():
    assert optimum.reliable(4, 2, 4, 16) == (-1, 5)
    grid = range(-4, 5, 2)
    maxima = [optimum.frontier(4, 2, 4-s)[abs(s)] for s in grid]
    assert maxima == [24, 20, 16, Q(46, 3), 16]
    for s, m in zip(grid, maxima, strict=True):
        target = max(s*s, 16-2*s)
        assert target <= m and target-s*s <= 4*(4-s)
    assert optimum.totals(6, 3, .5, 1) == optimum.totals(6, 3, Q(1, 2), 1)
    assert optimum.inverse(optimum.phi(.5, 3), 3) == Q(1, 2)
    with pytest.raises(ValueError):
        optimum.phi(1, 1)
    with pytest.raises(ValueError):
        optimum.inverse(-1, 3)


def test_mixed_list_potential_with_more_than_two_rivals():
    base = Q(65, 64)
    for q in (3, 4, 7, 12):
        for b in (1, 3, 8):
            h = 2*b
            for v in (list(range(1, q+1)), [11]+[1]*(q-1), [2]*q):
                total = sum(v)
                p = [Q(k, total+1) for k in v]
                u = [Q(k, total) for k in v]
                gain = sum(x**b*y*(1-y) for x, y in zip(p, u))
                assert gain >= (1-max(p)-b*Q(1, total+1))/q**b
                for delta in ([h]+[0]*(q-1), [-b, b]+[0]*(q-2), [-1, 0, 1]+[0]*(q-3)):
                    if sum(map(abs, delta)) > h:
                        continue
                    ratio = sum(k*base**d for k, d in zip(u, delta))**total
                    ratio /= base**sum(k*d for k, d in zip(v, delta))
                    var = sum(u[i]*u[j]*(delta[i]-delta[j])**2 for i, j in combinations(range(q), 2))
                    # For L >= 1, log L >= 2(L-1)/(L+1) by differentiation.
                    assert ratio >= 1
                    assert 2*(ratio-1)/(ratio+1)/total >= var/(2*65**2*base**(2*h))
