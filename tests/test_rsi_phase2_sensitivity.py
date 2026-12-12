from fractions import Fraction as F
from itertools import permutations
from math import log, sqrt

import numpy as np

from research.llm_rsi.phase2 import gates, pressure, protocol as p, search, sensitivity as s


def test_tie_bounds_are_attained_and_original_is_inside():
    score = np.array([[2., 2., 1., 1., 1.]])
    valid = np.array([[True, False, True, False, True]])
    values = []
    for perm in permutations(range(5)):
        q = [search.rank_estimate(valid[:, perm], score[:, perm], n)[1][0] for n in (2, 4)]
        values.append(q[0]-q[1])
    record = s.ties(valid, score, 2, 4)
    assert record["mixed"] == 2
    assert np.allclose([record[k] for k in ("lower", "upper", "original", "shuffled")],
                       [min(values), max(values), values[0], np.mean(values)], atol=1e-15)
    assert s.ties(valid, score*0, 2, 4)["shuffled"] == 0


def test_within_composition_and_plug_bias_at_small_counts():
    votes = np.array([[[1]*3, [0]*3], [[0]*3, [0]*3], [[1]*3, [1]*3]], dtype=bool)
    wrong = np.array([[1, 1], [1, 0], [0, 0]], dtype=bool)
    r = s.decomposition(votes, wrong)
    assert r["eligible"] == r["single"] == r["empty"] == 1
    assert r["pooled"] == r["plug"] == .25 and r["distinct"] == 0
    assert r["same"]-r["distinct"] == pressure.within(votes, wrong)["difference"] == .50


def test_extra_bands_have_joint_coverage_and_use_distinct_group_counts():
    assert 4*68/8192 < .05
    for blocks in (1, 2, 128):
        assert abs(float(s.bound(blocks))-sqrt(log(8192)/(3072*blocks))) < 2e-17
    results = {}
    for seed in p.RUNS:
        results[seed] = {side: {k: F(0) for k in (*p.GROWTH, "greedy")}
                         for name, a, b, _ in p.comparisons() for side in (a, b)}
    bands = s.noise(results)
    assert bands["C/greedy"]["radius"] == 0
    assert bands["B/pass64"]["radius"] == bands["C/rank_search/pass64"]["radius"]
    assert bands["B/pass1"]["radius"] < bands["C/rank_search/pass1"]["radius"]
    assert bands["B/pass64"]["radius"] < bands["C/step5/coverage"]["radius"]


def test_sensitivity_with_nonpositive_mean_and_seed_compensation():
    rows = {}
    for i in range(79):
        wins = 16 if i < 55 else (15 if i == 55 else 14)
        rows[str(i)] = dict(passed=i != 55, raw=p.sign_bound(wins), mean=-.1 if i == 55 else .1)
    assert set(s.alternative_holm(rows)) == {str(i) for i in range(56, 79)}
    floors, caps = gates.guard_limits(())
    cases, counts = {}, {}
    for seed in p.RUNS:
        value = F(3) if seed == p.RUNS[0] else F(5, 8)
        cases[seed] = {i: dict(**{**floors, **caps, "unique": value},
                              **{f"rung{n}": 0 for n in p.CELLS}) for i in p.HISTORY}
        counts[seed] = {i: (151, 151) if seed == p.RUNS[0] else (0, 10) for i in p.HISTORY}
    row = s.seeds(cases, counts, ())[1]
    assert row["precision"]["passing"] == row["unique"]["passing"] == 1
    assert row["unique"]["clipped_mean"] < .75 and row["precision"]["median"] == 0
    assert row["kl"]["passing"] == 16
