from itertools import product

import numpy as np

from research.llm_rsi.phase3.choice_proof import bounds, weighted


def test_reward_box_sharp_including_ties_and_useless_questions():
    for m in range(1, 5):
        sets = [tuple(i for i in range(m) if bits >> i & 1) for bits in range(1 << m)]
        groups = {}
        for visible in sets:
            choices = [[s for s in sets if j in s and set(s) <= set(visible)]
                       if j in visible else [()] for j in range(m)]
            for replies in product(*choices):
                counts = tuple(map(len, replies))
                k = counts.index(max(counts))
                groups.setdefault((k, replies[k]), set()).add(counts)
        for (k, reply), values in groups.items():
            lo, hi = bounds(np.zeros(m, int), np.arange(m), np.array([k]),
                            np.array([reply], dtype=int))
            assert set(product(*(range(i, j+1) for i,j in zip(lo, hi)))) == values


def test_weighting_matches_duplicating_rows_and_free_intercept():
    rng = np.random.default_rng(593)
    x = rng.normal(size=(14, 3))
    y = rng.normal(size=len(x))
    w = rng.integers(0,4,len(x))
    extra = np.repeat(np.arange(len(x)), w)
    ref = weighted(x[extra], y[extra], np.ones(len(extra)))
    np.testing.assert_allclose(weighted(x+2, y+7, w), ref)
