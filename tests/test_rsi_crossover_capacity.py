from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
from math import factorial

import numpy as np
import pytest

from research.llm_rsi.phase2.crossover import capacity as cap


def brute(classes, gamma, budget):
    """Enumerate full-action vertices and every segment crossing the precision constraint."""
    points = []
    for rule in product(*((Q(-1), *ps) for _, ps in classes)):
        s = sum(m*p for p, (m, _) in zip(rule, classes) if p >= 0)
        f = sum(m*(1-p) for p, (m, _) in zip(rule, classes) if p >= 0)
        points.append((s, f-gamma*s-budget))
    best = max(s for s, w in points if w <= 0)
    for (s, u), (t, v) in combinations(points, 2):
        if u*v < 0:
            best = max(best, (s*v-t*u)/(v-u))
    return best


def test_primal_dual_identity_matches_all_rule_mixtures():
    rng = np.random.default_rng(215)
    for _ in range(40):
        classes = [(Q(int(rng.integers(1, 6)), 2), [Q(int(x), 8) for x in rng.integers(9, size=2)])
                   for _ in range(3)]
        masses = Counter()
        for m, pairs in classes:
            masses[max(pairs)] += m
        for gamma, budget in ((Q(1), Q()), (Q(7, 5), Q(2, 7)), (Q(), Q(1, 3))):
            exact = cap.optimum(masses, gamma, budget)
            assert exact["correct"] == brute(classes, gamma, budget)
    assert cap.optimum({Q(3, 4): 2, Q(1, 4): 4}) == dict(correct=2, wrong=2, price=Q(1, 2))
    assert cap.optimum({Q(1, 2): 7})["correct"] == Q(7, 2)
    assert cap.optimum({Q(0): 7})["correct"] == 0
    with pytest.raises(ValueError):
        cap.optimum({Q(1): 0})


def test_histogram_never_sees_draw_order_and_counts_duplicates():
    # Uniformly choosing a vote category gives 2/3 or 1/6, even after permutation.
    a = np.zeros((3, 8), np.uint8)
    a[:, :2] = 3
    b = np.zeros_like(a)
    y = np.ones_like(a)
    y[:2, :2] = 0
    y[:, 2] = 0
    indices = np.random.default_rng(44).random(a.shape).argsort(1)
    p = [np.take_along_axis(x, indices, 1) for x in (y, a, b)]
    assert cap.strata(*p) == cap.strata(y, a, b) == {Q(2, 3): 3}
    d = cap.Data()
    d.include("A", *p)
    assert d.groups == d.hits == Q(3, 2) and d.correct == 1 and d.wrong == Q(1, 2)
    d.include("B", *p)
    assert d.groups == d.hits == 3 and d.correct == 1 and d.wrong == Q(1, 2)
    result = cap.measure(d, confidence=False)
    assert result["empirical"] == Q(2, 3) and result["witness_recovery"] == Q(1, 3)


def test_sparse_cells_can_bias_in_either_direction():
    # One observation per histogram, one uniformly random correct pair among eight.
    assert cap.optimum({Q(1, 8): 8})["correct"] == 0
    assert cap.optimum({Q(1): 8})["correct"] == 8
    # Every vote identical, half the groups have 3 successes and half have 5.
    observed = [cap.optimum({Q(t, 8): 1})["correct"] for t in (3, 5)]
    assert sum(observed)/2 < cap.optimum({Q(1, 2): 1})["correct"]


def test_fixed_optimizer_certificates_and_edges():
    assert sum(Q(8**j, factorial(j)) for j in range(13)) > 2500
    assert Q(105, 2500) == Q(42, 1000) and cap.E**2 >= 4*24576 > (cap.E-1)**2
    assert cap.measure(cap.Data(24576, 0, 0, 0, Counter({Q(): 24576})),
                       confidence=True)["upper"] == 1
    data = cap.Data(Q(24576), Q(1256), Q(0), Q(0),
                    Counter({Q(1, 8): Q(1256), Q(0): Q(24576-1256)}))
    result = cap.measure(data, confidence=True)
    assert result["upper"] >= Q(1, 4)
    for k in cap.K:
        a = Q(1, 2*(k-1))
        for s, f in product(range(0, 500, 6), repeat=2):
            # Confidence relaxation with integrated action probabilities.
            if Q(f-s, k) - Q(s+f, 2*k*(k-1)) <= 8:
                assert f*(1-a) <= s*(1+a)+8*k
    with pytest.raises(ValueError, match="24576"):
        cap.measure(cap.Data(), confidence=True)
