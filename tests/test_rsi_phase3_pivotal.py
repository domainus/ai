"""Independent enumerations for the active-query opportunity bounds."""
from collections import Counter
from fractions import Fraction
from functools import reduce
from operator import xor

import numpy as np
import pytest

from research.llm_rsi.phase3 import pivotal as cap, pivotal_design as plan


def span(rows):
    result = {0}
    for v in rows:
        result |= {u ^ v for u in result}
    return result


def test_unidentifiable_partner_and_missing_responses():
    for k, m in ((1, 2), (3, 2), (5, 3), (7, 3)):
        rows = list(plan.pivotal_basis(k, m))
        assert len(span(rows)) == 2**(m+k)
        active = [x for x in rows if x < 1 << (k+m)]
        assert len(span(active)) == 2**(m+k-1)
        if k > 5:
            continue
        bits = range(1 << (k+1), 1 << (k+m+1))
        targets = Counter(tuple((row & a).bit_count()%2 for row in rows) for a in bits)
        assert len(targets) == (1 << k)*((1 << m)-1)
        assert set(targets.values()) == {2}
        for step in (1, 2, 5, 7, 12):
            sample = rows[::step]
            rank = len(span(sample))
            known = len(span([x % (2 << k) for x in sample]))
            assert len({f[::step] for f in targets}) == rank - (known if rank == known << m else 0)


def test_design_family_and_small_optimality_by_syndrome_enumeration():
    for s in range(3, 9):
        for d in range((1 << s)+1, (2 << s)-1-s):
            cols = plan.table(d, s)
            counts = Counter(cols)
            assert len(cols) == d+s and reduce(xor, cols) == 0
            assert set(range(1, 1 << s)) <= counts.keys()
            missing = (2 << s)-1-len(cols)
            assert sum(counts[i] == 1 for i in range(1, 1 << s)) + (0 not in counts) == (
                3 if missing == 2 else missing)
    # Every nonzero syndrome must occur. Enumerate ways to spend all remaining columns.
    from itertools import combinations_with_replacement
    for n, expected in ((12, 3), (13, 3), (14, 1), (15, 0)):
        assert min(7-len(set(a)-{0}) + (0 not in a)
                   for a in combinations_with_replacement(range(8), n-7)
                   if reduce(xor, a) == 0) == expected


@pytest.mark.parametrize("d,holes", [(9, 6), (10, 6), (11, 2)])
def test_every_transcript(d, holes):
    t = d+3
    full = (1 << t)-1
    words = set(plan.static_words(d, 3))
    assert {0, full} <= words and len(words) == 1 << d
    targets = words-{0, full}
    near = targets | {w ^ (1 << i) for w in targets for i in range(t)}
    missed = set(range(1 << t))-near
    assert len(missed) == holes
    assert all(any(w ^ (1 << j) in near for j in range(t)) for w in missed)

    def suffix(rows, code):
        return sum((int(code & v).bit_count()%2) << j for j, v in enumerate(rows))

    valid = set(range(1, (1 << d)-1))
    for prefix in range(1 << d):
        queries = plan.adaptive_rows(prefix, d, 3)
        assert len(set(queries)) == 3 and all(v.bit_count() == 5 for v in queries)
        single = [prefix ^ (1 << j) for j in range(d)]
        assert {suffix(queries, w) for w in single if w in valid} == set(range(8))

    e = Fraction(1, 5)
    a, f = plan.exact(d, 3, e)
    measured = (len(valid)*4**t + (len(near)-len(valid))*4**(t-1) + holes*4**(t-2))
    assert f == Fraction(measured, len(valid)*5**t)
    assert a-f == Fraction(holes*3*4**(t-2), len(valid)*5**t)


def test_likelihood_paths_and_uniform_bounds():
    e, r = Fraction(1, 4), Fraction(1, 2)
    for t in range(1, 7):
        values, _ = cap.certify(t)
        for x in (0, e, Fraction(1, 2)):
            for y in (0, r, 1):
                a, split, fixed = (cap.evaluate(w, x, y) for w in values)
                assert a >= split >= fixed
                assert a-split <= Fraction(9, 8192)
    assert a == Fraction(1, 6)
    assert cap.evaluate(values[0]-values[1], e, r) == Fraction(9, 8192)
    one = cap.value(cap.ROOT, 5, "all")
    assert cap.evaluate(one, Fraction(1, 5), 0) == Fraction(6208, 9375)
    # Check the probability of one prefix against its two one-bit extensions.
    state = ((1, 0), (0, 0), (2, 0), (0, 1))
    masses = cap.likelihood(state)
    for j in range(4):
        a, b = state[j]
        children = [cap.likelihood(state[:j]+((a+1-c, b+c),)+state[j+1:]) for c in (0, 1)]
        for parent, child in zip(masses, np.add(*children), strict=True):
            assert cap.evaluate(child, e, r) == cap.evaluate(parent, e, r)
