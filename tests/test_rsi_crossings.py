"""Synthetic dyadic checks for the post-retirement interval certificate."""

from fractions import Fraction as Q
from itertools import combinations_with_replacement

import numpy as np
import pytest

from research.llm_rsi.diagnostics.crossings import certify
from research.llm_rsi.diagnostics.sensitivity import omitted, perturb


def test_complete_partition_against_exact_sums():
    # All unequal two-point mixtures on a small lattice, including crossing and tied budgets.
    rows = list(combinations_with_replacement((.125, .25, .5, .75), 2))
    seen = set()
    for a in rows:
        for b in rows:
            def exact(k):
                return sum((1-Q(y))**k - (1-Q(x))**k for x, y in zip(a, b))

            if exact(1) == 0:
                with pytest.raises(ArithmeticError):
                    certify(a, b, 32)
                continue
            result = certify(a, b, 32)
            spans = result["runs"]
            seen.add((len(spans), spans[0]["sign"]))
            assert spans[0]["from"] == 1 and spans[-1]["through"] is None
            for k in range(1, 65):
                s, = [r["sign"] for r in spans if r["from"] <= k <= (r["through"] or k)]
                assert s*exact(k) > 0
            for cell in result["boundary_values"]:
                n = int(cell["denominator"])*exact(cell["k"])/2
                assert int(cell["lower"]) <= n <= int(cell["upper"])
    assert seen == {(1, 1), (1, -1), (2, 1), (2, -1)}


def test_inconclusive_tail_and_input_rejection():
    with pytest.raises(ArithmeticError, match="tail"):
        certify([.25, .375], [.125, .625], 2)
    with pytest.raises(ValueError):
        certify([.25], [.75], 1)


def test_sensitivity_units():
    a = np.array([[.125, .75], [.25, .5], [.125, .25]])
    b = a[::-1]
    assert omitted(a, b, 4) == ["----", "====", "++++"]
    for s in (-1, 1):
        short = a.ravel()
        result = perturb(short, s, 42)
        for x, y in zip(short, result):
            assert s*(Q(y)-Q(x)*(1+s*Q(1, 2**42))) > 0
