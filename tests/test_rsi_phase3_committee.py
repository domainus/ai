from itertools import permutations
from random import Random

import numpy as np
import pytest

from research.llm_rsi.phase3 import committee as c, inquiry_rule as q
from research.llm_rsi.phase3 import query_trial as trial, schedule as s, teach_queries as tq

WORDS = ["+2N-5H+1C|", "-1F+1C-2P|", "+4I+2K-4H|",
         "-3E+7A-6L|", "-6B+8P+8A|", "+1L+1H-9N|"]
PROGRAMS = [q.BASE]+[c.revise(q.BASE, q.delta(w)) for w in WORDS]


def test_all_marginals_match_explicit_permutations():
    e = q.Histograms()
    for n in range(2, 7):
        possible = list(permutations(range(1, n+1)))
        for i in range(16):
            rng = Random(i)
            masks = tuple(rng.randrange(1, 1 << n) for _ in range(n))
            valid = [p for p in possible if all((m >> (v-1)) & 1 for m, v in zip(masks, p))]
            if valid:
                expected = [np.bincount(row, minlength=n+1)[1:] for row in zip(*valid)]
                np.testing.assert_array_equal(e.counts(masks), expected)
            else:
                with pytest.raises(ValueError):
                    e.counts(masks)
    assert np.all(e.counts((4095,)*12) == 39916800)


def test_grouped_trees_against_separate_posterior_update():
    catalog = c.exercise(13)
    m, n = catalog.shape
    assert len(set(map(tuple, catalog))) == m == c.CASES
    sizes = c.leaf_sizes(catalog, PROGRAMS)
    first = c.offer(catalog, PROGRAMS)
    for j, prog in enumerate(PROGRAMS):
        for r in range(0, m, 9):
            live = catalog
            for step in range(len(sizes)):
                if len(live) > 1:
                    h = np.array([np.bincount(col, minlength=n+1)[1:] for col in live.T])
                    i, t = q.decide(h, len(sizes)-step, prog)
                    if not step:
                        assert first.tests[first.choices[j]] == (i, t-1)
                    live = live[(live[:, i] <= t) == (catalog[r, i] <= t)]
                assert len(live) == sizes[step, j, r]
    # Sum of reciprocal leaf sizes over all rows is the number of occupied leaves.
    rewards = c.values(sizes, 7, False)
    auxiliary = (1/sizes).sum(axis=-1)
    np.testing.assert_allclose(auxiliary, np.rint(auxiliary))
    expected = auxiliary[-1]*(1+m*len(sizes))+auxiliary.sum(axis=0)
    np.testing.assert_allclose([v/c.lcm(*range(1, m+1)) for v in rewards], expected)
    with pytest.raises(ValueError):
        q.delta("arbitrary")


def test_query_order_can_change_with_reply_and_exhaustion_is_enforced():
    offers = [c.Offer(tuple(map(int, f"{i:07b}")), ((0, 0), (1, 0))) for i in range(1, 33)]
    a = c.select(offers, lambda *_: 1, q.BASE)[1]
    b = c.select(offers, lambda *_: -1, q.BASE)[1]
    assert a["questions"][0][:2] == b["questions"][0][:2]
    assert a["questions"][1][0] != b["questions"][1][0]
    assert len({i for i, _, _ in a["questions"]}) == c.LABELS
    catalog = c.exercise(14)
    exam = c.Bench([catalog]*8, PROGRAMS, [c.offer(catalog, PROGRAMS)]*8, 1)
    for i in range(6):
        assert exam.ask(i, 0, True) == 0
    with pytest.raises(ValueError):
        exam.ask(6, 0, False)


def test_cumulative_calibration_and_abstention():
    profile = tuple(Random(1).sample(s.RUNTIME, 12))
    for method in ["bisect", q.MEDIAN, PROGRAMS[3]]:
        asks = []
        def probe(i, t):
            asks.append((i, t))
            return profile[i] <= t

        rows, upper, size, rank = trial.calibrate(method, probe)
        assert asks == [(i, t) for i, t, _ in rows] and len(rows) == 29
        allowed = [rank(i) for i in range(size)]
        assert profile in allowed and upper == tuple(map(max, zip(*allowed)))
        blocks = s.graph(97, 2)
        for j, d in enumerate(allowed):
            length, plan = s.schedule(list(map(s.Ready, blocks)), d, 8+j)
            flags = trial.certify(blocks, plan, upper, profile, length <= s.deadline(len(blocks)))
            assert bool(flags[0]) == all(s.check(blocks, plan, alt) for alt in allowed)


def test_same_inputs_until_the_actor_changes():
    draws = [{"raw": WORDS}]*3
    a, b, d = [tq.history(43, draws, arm, False) for arm in ("self", "first", "static")]
    assert a[:2] == b[:2] and a[0] == d[0]
    assert a[2]["actor"] == a[1]["live"] and b[2]["actor"] == a[0]["live"]
    for x in a+b+d:
        assert len(x["questions"]) == c.LABELS
