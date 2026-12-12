"""Finite attempts to falsify the allocation boundary on independent fixtures."""

from fractions import Fraction as Q
from itertools import combinations, product
from math import comb
from pathlib import Path

import pytest

from research.llm_rsi.parity import law
from research.llm_rsi.parity.certificate import certificate, embedding
from research.llm_rsi.records import load


def test_rebuild_certificate():
    assert certificate() == load(Path(law.__file__).with_name("certificate.json"))


def test_all_subset_laws():
    for b, h in product(range(1, 10), range(1, 8)):
        k, r = divmod(b, h)
        values = []
        for y in range(b+1):
            z = [1]*y+[-1]*(b-y)
            score = Q(0)
            for count, weight in ((k, h-r), (k+1, r)):
                if weight:
                    score += Q(weight*h, comb(b, count))*sum(sum(s)**2 for s in combinations(z, count))
            values.append(score)
        assert min(values) == values[b//2] == law.optimal(b, h)
        assert law.optimal(b, h, True) == min(values)-r*(h-r)
        assert min(values) >= law.moment("drop", b, h)


def test_degenerate_and_odd_panels():
    assert law.distribution("quota", 16) == {-16: Q(7, 30), 0: Q(8, 15), 16: Q(7, 30)}
    assert law.distribution("shared", 15) == {-8: Q(1, 16), 0: Q(7, 8), 8: Q(1, 16)}
    for rule in law.RULES:
        for b in law.SIZES:
            d = law.distribution(rule, b, 1)
            assert d == law.distribution("signed", b)
            if b == 16 and rule in ("slate", "shared", "signed"):
                assert d == law.distribution(rule, b) == {0: Q(1)}
    assert law.moment("slate", 16, groups=[5, 5, 6]) == 14
    assert law.moment("shuffle", 16, groups=[16]) == 0


def test_private_vs_revealed():
    # On revealing a pair before grading, opposite signs always cancel its credit.
    pairs = list(combinations(range(16), 2))
    assert law.optimal(16, 8) == Q(1792, 15)
    assert all(sum((8 if i in pair else 0)*(1 if i == pair[0] else -1)
                   for i in range(16)) == 0 for pair in pairs)
    assert law.moment("signed", 175) == 1 and law.moment("signed", 176) == 0


def test_clock_boundary_and_invalid_inputs():
    assert embedding(-2, 3, Q(3)) == 0
    assert embedding(-2, 3, Q(1, 2)) == 6
    for b in (-3, 0, 2.1, True):
        with pytest.raises(ValueError):
            law.moment("signed", b)
    with pytest.raises(ValueError):
        law.moment("slate", 4, groups=(3, 0, 1))
    with pytest.raises(ValueError):
        law.distribution("quota", 17)
    with pytest.raises(ValueError):
        embedding(-2, 5, Q(-3))
