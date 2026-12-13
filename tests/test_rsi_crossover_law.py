from fractions import Fraction as Q
from functools import cache
from itertools import combinations_with_replacement
from math import factorial

import numpy as np
import pytest

from research.llm_rsi.phase2.crossover import law


@cache
def first(indices):
    """Condition on the first draw. A reject removes that index, then starts again."""
    if not indices:
        return Q()
    value = Q()
    for i, (hit, match) in enumerate(indices):
        other = indices[:i]+indices[i+1:]
        value += Q(match, 3) + Q(3-hit, 3)*first(other)
    return value/len(indices)


def test_all_guard_counts():
    # votes, wrong, probability of stopping and of stopping wrong in thirds.
    kinds = [(0, 0, 0, 0), (2, 0, 1, 0), (2, 1, 1, 1), (3, 0, 3, 0), (3, 1, 3, 3)]
    groups = np.array(list(combinations_with_replacement(kinds, 8)))
    v, wrong, stop, match = groups.transpose(2, 0, 1)
    bad, good = law.wins(v, wrong.astype(bool))
    assert len(bad) == 495
    for k in range(len(bad)):
        stops = tuple(map(int, stop[k]))
        hits = tuple(map(int, match[k]))
        assert Q(int(bad[k]), law.L) == first(tuple(zip(stops, hits)))
        assert Q(int(bad[k]+good[k]), law.L) == first(tuple(zip(stops, stops)))


def test_all_shared_coin_patterns():
    # left votes, right votes, P(union) and P(match) in thirds. All wrong.
    kinds = [(1, 0, 0, 0), (1, 2, 1, 0), (2, 2, 1, 1), (3, 1, 3, 0),
             (2, 3, 3, 1), (3, 3, 3, 3)]
    groups = np.array(list(combinations_with_replacement(kinds, 8)))
    a, b, stop, agree = groups.transpose(2, 0, 1)
    wrong = np.ones_like(a, bool)
    same = law.matched(a, b, wrong)
    assert len(same) == 1287 and np.array_equal(same, law.matched(b, a, wrong))
    for k, value in enumerate(same):
        target = first(tuple(zip(map(int, stop[k]), map(int, agree[k]))))
        assert Q(int(value), law.L) == target
    assert not law.matched(a, b, ~wrong).any()
    assert (same <= np.minimum(law.wins(a, wrong)[0], law.wins(b, wrong)[0])).all()
    with pytest.raises(ValueError):
        law.matched(a, b+1, wrong)
    with pytest.raises(ValueError):
        law.wins(a[:, 1:], wrong)


def test_exponential_series_and_oversized_second_moment():
    assert sum(Q(8**k, factorial(k)) for k in range(13)) > 2048
    assert Q(98, 2048) < Q(1, 20)
    assert law.L == 5_511_240
    v = np.full(122_880, 2*law.UNIT, np.int64)
    n, total, ss = law.moments(v, 2)
    assert ss == 59_717_254_521_028_608_000 > np.iinfo(np.int64).max
    assert law.interval([(n, total, ss)], 2)["second"] == 4
    with pytest.raises(ValueError):
        law.moments(-v, 1)


def fixture(a, b, p):
    # Students have teacher, partner and placebo excesses on exact L grid.
    values = dict.fromkeys(("0A", "0B"), 0)
    values.update(AA=a, BB=a, AB=b, BA=b, PA=p, PB=p)
    row = law.effects(values)
    return {x: law.moments(np.full(7680, v, np.int64), law.BOUNDS[x]) for x, v in row.items()}


def test_strict_tests_and_holm_ties():
    full = fixture(law.L, law.L, law.L)
    miss = fixture(law.L, law.L, law.L//2)
    assert law.sign(7) == Q(9, 256)
    _, tests = law.assess([full]*14 + [miss]*2)
    assert tests["D"]["holm"] == tests["2T-D"]["holm"] == Q(3, 256)
    assert tests["2P-D"]["blocks"][-1] == 0
    assert tests["2P-D"]["holm"] == Q(9, 256)
    assert all(t["decision"] == "supported" for t in tests.values())
    _, tests = law.assess([full]*14 + [fixture(0, 0, 0)]*2)
    assert all(t["holm"] == Q(27, 256) and t["decision"] == "unresolved" for t in tests.values())
    _, tests = law.assess([fixture(law.L, 0, 0)]*16)
    assert tests["2T-D"]["decision"] == "missed" and tests["2T-D"]["against"]
    with pytest.raises(ValueError):
        law.assess([full]*15)


def test_marginal_excess_can_have_no_common_winner():
    a = np.zeros((7680, 8), int)
    b = np.zeros_like(a)
    a[:192, 0] = b[192:384, 0] = 3
    wrong = np.ones_like(a, bool)
    assert not law.matched(a, b, wrong).any()
    own, other = (law.wins(v, wrong)[0] for v in (a, b))
    values = dict(AA=own, BB=own, AB=other, BA=other, PA=own, PB=own, **{"0A": 0, "0B": 0})
    row = {k: law.moments(v, law.BOUNDS[k]) for k, v in law.effects(values).items()}
    estimates, tests = law.assess([row]*16)
    assert all(estimates[k]["mean"] == Q(1, 40) for k in "DTP")
    assert all(t["decision"] == "supported" for t in tests.values())
