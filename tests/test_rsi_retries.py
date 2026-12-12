from fractions import Fraction
from itertools import product

import pytest

from research.llm_rsi.diagnostics.retries import compare, difference, misses, powers


def test_outward_rounding_including_tiny_complements():
    for m, k in product(range(17), (1, 2, 3, 8, 17, 123)):
        a, b = powers(m, k, 4)
        assert 0 <= a <= 16*Fraction(m, 16)**k <= b <= 16
    for k in (1, 3, 10, 100):
        x, y, den = misses([2.**-60, .25], [2.**-59, .625])
        d = difference(x, y, den, k)
        exact = sum(Fraction(b, den)**k-Fraction(a, den)**k for a, b in zip(x, y))/2
        assert int(d["lower"]) <= exact*int(d["denominator"]) <= int(d["upper"])
    with pytest.raises(ValueError):
        misses([0.], [.5])
    with pytest.raises(ValueError):
        powers(4, 0, 5)


def test_sharpening_crossing_and_identical_distributions():
    result = compare([.25, .75], [.01, .999])
    assert result["quantile_sign_runs"] == [(1, 1), (-1, 1)]
    assert [(a["k"], a["sign"]) for a in result["crossing"]] == [(1, -1), (2, 1)]
    assert int(result["minimum_partial_sums"][1]["min_numerator"]) > 0
    equal = compare([.75, .25], [.25, .75])
    assert equal["crossing"] is None and all(r["sign"] == 0 for r in equal["differences"])
