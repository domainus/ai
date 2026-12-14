from fractions import Fraction as Q

import numpy as np

from research.llm_rsi.phase3 import pooled as p


def test_sharp_against_all_stopping_policies():
    for n in range(1, 49):
        a = p.prior(n)
        d = p.price(n)
        assert p.charge(a, d) == sum(a)*d
        lengths = [p.paired(n, i) for i in range(max(1, n//2))]
        for row in lengths:
            cuts = p.tree(row)
            for j in range(n):
                i, k = 0, n
                for _ in range(row[j]):
                    m = cuts[i, k]
                    if j < m:
                        k = m
                    else:
                        i = m
                assert (i, k) == (j, j+1)
        assert max(np.array(lengths).sum(0)) == d*len(lengths)
    assert [p.price(i) for i in (3, 5, 6, 7, 32, 64)] == [2, Q(5, 2), Q(8, 3), 3, 5, 6]


def test_optimal_expected_cost_is_achieved_by_its_answers():
    rng = np.random.default_rng(9189)
    for n in (1, 2, 3, 8, 11, 18):
        w = rng.integers(0, 10, (8, n))
        w[:, 0] += 1
        prob = w/w.sum(1, keepdims=True)
        value, cuts = p.optimal(prob)
        for h, row in enumerate(w):
            total = 0
            for j, weight in enumerate(row):
                i, k = 0, n
                while k-i > 1:
                    m = cuts[h, i, k]
                    assert i < m < k
                    total += int(weight)
                    if j < m:
                        k = m
                    else:
                        i = m
            assert p.charge(row.tolist(), n) == total
            assert abs(value[h]-total/row.sum()) < 1.e-12
            assert value[h] <= float(p.price(n))+1.e-12


def test_tiny_uniform_suffix_retains_balanced_subtree():
    w = np.array([[1.] + [np.exp(-38)]*19])
    _, cuts = p.optimal(w / w.sum())
    def depth(i, j):
        if j == i+1:
            return 0
        k = cuts[0, i, j]
        return 1+max(depth(i, k), depth(k, j))
    assert cuts[0, 0, 20] == 1
    assert depth(0, 20) == 6
