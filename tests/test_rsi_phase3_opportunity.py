from itertools import permutations, product
from math import comb

import pytest

from research.llm_rsi.phase3.opportunity import compare


def exhaustive(tickets, fuel, order=None):
    if not fuel or not tickets[0]:
        return len(tickets)*comb(3-len(tickets[0]), 2)
    gains = []
    for i in (range(len(tickets[0])) if order is None else [0]):
        good = [v[:i]+v[i+1:] for v in tickets if v[i] == 1]
        bad = [v[:i]+(v[i]-1,)+v[i+1:] for v in tickets if v[i] > 1]
        gains.append(sum(exhaustive(a, fuel-1, order) for a in [good, bad] if a))
    return max(gains)


def test_independent_path_enumeration():
    for rows in ([[1, 4], [2], [2, 3, 3]], [[1, 1, 8], [3, 3], [1, 3]]):
        for b in range(1, 7):
            a = compare(rows, b)
            assert a["adaptive"] == exhaustive(list(product(*rows)), b)
            assert a["given"] == exhaustive(list(product(*rows)), b, True)
            assert a["best_order"] == max(exhaustive(list(product(*p)), b, True)
                                          for p in permutations(rows))
            capped = [[min(t, b+1) for t in row] for row in rows]
            assert compare(capped, b) == a


def test_switch_when_late():
    result = compare([[1, 100], [1, 99], [1]], 3)
    assert result["adaptive"] == result["revealed"] == 5
    assert result["best_order"] == 4
    with pytest.raises(ValueError):
        compare([[0], [2]], 1)
