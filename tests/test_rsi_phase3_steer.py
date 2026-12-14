"""Binary teaching. Exhaustively enumerate replies and designs on tiny trees."""

from fractions import Fraction
from functools import cache
from itertools import product
from math import log, sqrt

import pytest

from research.llm_rsi.phase3 import steer_law as st


@cache
def brute(n, s, r):
    if n == 0:
        return s*s

    def value(batch):
        val = 0
        for replies in product((-1, 1), repeat=len(batch)):
            same = sum(i == j for i, j in zip(batch, replies, strict=True))
            rest = brute(n-len(batch), s+sum(replies), r-1)
            val += Fraction(3**same, 4**len(batch))*rest
        return val

    if not r:
        raise ValueError("no batches left")
    return min(value(batch) for b in range(n if r == 1 else 1, n+1)
               for batch in product((-1, 1), repeat=b))


def test_ordered_design_tree():
    for n in range(1, 7):
        for r, (loss, t, j) in enumerate(st.optimal(n, n), 1):
            assert loss == brute(n, 0, r)
            assert 0 <= j <= t <= n


def test_first_exact_equality():
    for n in range(1, 21):
        rows = st.optimal(n, n)
        loss = [item[0] for item in rows]
        assert loss == sorted(loss, reverse=True)
        assert loss[0] == Fraction(3*n+(n % 2), 4)
        assert loss[-1] == st.online(n)
        assert loss.index(loss[-1]) == n//2


def test_two_batch_constant_and_edge_cases():
    for delta in (.1, .5, .8):
        v = 1-delta**2
        assert st.risk(64, 1, delta) == pytest.approx(64*v)
        assert st.risk(64, 2, delta) == pytest.approx(v*sqrt(v*64*log(64))/delta)
    for n, r in ((0, 1), (2, 3), (1, 0), (2, True)):
        with pytest.raises(ValueError):
            st.optimal(n, r)


def test_exact_table():
    rows = st.optimal(64, 6)
    assert [t for _, t, j in rows] == [64, 48, 40, 38, 36, 32]
    assert [round(float(loss), 3) for loss, _, _ in rows] == [
        48., 14.478, 7.744, 5.170, 4.026, 3.281]
