"""Exact integer checks. Ties and unrequested distant crossings never affect this forecast."""

import numpy as np
from research.llm_rsi.diagnostics.forecast7 import evidence


def test_exact_tie_and_close_positive():
    a, b = np.array([9/16, 12/16]), np.array([8/16, 15/16])
    assert [evidence(a, b, k)["mean_sign"] for k in (1, 2, 3)] == [-1, 0, 1]
    assert not evidence(a, b, 2)["positive_prefixes"]
    a, b = np.array([2.**-200, 2.**-199]), np.array([2.**-201, 5*2.**-201])
    assert evidence(a, b, 2)["mean_sign"] == 1
    assert not evidence(a, b, 2)["margin_0.15"]
    assert evidence(np.array([.5]), np.array([.125]), 1)["margin_0.15"]
