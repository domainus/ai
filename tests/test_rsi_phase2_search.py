from fractions import Fraction as Q
from itertools import combinations, permutations, product

import numpy as np
import pytest

from research.llm_rsi.phase2.search import (admission, binary_law, first_estimate, hit, rank_estimate,
                                           report_votes, triple_interval)


def test_sharp_corners_and_identified_guard():
    words = list(product((0, 1), repeat=3))
    for bits in range(1, 256):
        law = [Q(bits >> i & 1, bits.bit_count()) for i in range(8)]
        one = [sum(p*x[j] for p, x in zip(law, words)) for j in range(3)]
        two = [sum(p*x[j]*x[k] for p, x in zip(law, words)) for j, k in combinations(range(3), 2)]
        low, high = triple_interval(one, two)
        assert low <= law[-1] <= high
        for t in (low, high):
            altered = [p+(-1)**(3-sum(x))*(t-law[-1]) for x, p in zip(words, law)]
            assert sum(altered) == 1 and min(altered) == 0 and altered[-1] == t
            for j in range(3):
                assert sum(p*x[j] for p, x in zip(altered, words)) == one[j]
            for (j, k), pair in zip(combinations(range(3), 2), two):
                assert sum(p*x[j]*x[k] for p, x in zip(altered, words)) == pair
        assert admission(one, two, Q(1, 3)) == (sum(two)/3,)*2
    with pytest.raises(ValueError):
        triple_interval((0, 0, 0), (1, 1, 1))


def test_search_law_from_full_events():
    for p, a, f in product([Q(0), Q(1, 3), Q(1)], repeat=3):
        for n in range(1, 5):
            cells = [(True, True, p*a), (True, False, p*(1-a)),
                     (False, True, (1-p)*f), (False, False, (1-p)*(1-f))]
            expected = [Q(0)]*3
            for seq in product(cells, repeat=n):
                w = Q(1)
                for _, _, d in seq:
                    w *= d
                good, yes, _ = next((item for item in seq if item[1]), seq[0])
                for j, v in enumerate((yes, good, yes and not good)):
                    expected[j] += w*v
            assert tuple(expected) == binary_law(p, a, f, n)


def test_without_replacement_statistics():
    patterns = np.array(list(product((False, True), repeat=4)))
    correct = np.repeat(patterns, 16, 0)
    passed = np.tile(patterns, (16, 1))
    score = np.tile(np.array([.2, .7, .7, .4]), (len(correct), 1))
    for width in range(1, 5):
        totals = []
        for ix in permutations(range(4), width):
            keep = passed[:, ix]
            win = correct[:, ix][np.arange(len(correct)), keep.argmax(1)]
            totals.append([keep.any(1), win, ~win & keep.any(1)])
        np.testing.assert_allclose(first_estimate(correct, passed, width), np.mean(totals, 0), atol=1e-14)
        best, any_hit = [], []
        for ix in combinations(range(4), width):
            idx = np.array(ix)[score[:, ix].argmax(1)]
            best.append([score[np.arange(len(score)), idx], correct[np.arange(len(score)), idx]])
            any_hit.append(correct[:, ix].any(1))
        np.testing.assert_allclose(rank_estimate(correct, score, width), np.mean(best, 0))
        np.testing.assert_allclose(hit(4, correct.sum(1), width), np.mean(any_hit, 0))


def test_vote_report_degenerate():
    v = np.array([[1, 0, 1], [0, 1, 1], [0, 0, 0]], bool)
    r = report_votes(v, np.array([False, False, True]))
    assert r["false_positive"]["correlation"] == [-1, None, None]
    assert r["false_negative"]["errors"] == [1, 1, 1]


def test_perfect_feedback_can_reduce_every_retry_budget():
    # Odds on train are 1, then 2. On a second input the same step halves them.
    p, q = Q(1, 2), Q(1, 3)
    for k in (1, 4, 16, 64):
        assert 1-(1-q)**k < 1-(1-p)**k < 1-q**k


def test_early_stopping_gradient_and_search_increment():
    for p, a, f in product([Q(1, 5), Q(1, 2), Q(3, 4)], repeat=3):
        r = 1-p*a-(1-p)*f
        for n in range(1, 5):
            _, valid, _ = binary_law(p, a, f, n)
            _, nxt, _ = binary_law(p, a, f, n+1)
            assert nxt-valid == p*(1-p)*(a-f)*r**(n-1)
            cells = ((p*a, 1-p), ((1-p)*f, -p), (r, 0))
            total = Q(0)
            for seq in product(cells, repeat=n):
                w = Q(1)
                for mass, _ in seq:
                    w *= mass
                total += w*next((g for _, g in seq if g), 0)
            assert total == p*(1-p)*(a-f)*sum(r**j for j in range(n))


@pytest.mark.parametrize("dtype, low", [(np.uint8, 0), (np.int8, -128), (np.bool_, 0)])
def test_first_max_respects_integer_extremes_and_ties(dtype, low):
    s = np.array([[low, 1, 1]], dtype=dtype)
    score, valid = rank_estimate(np.array([[False, True, False]]), s, 3)
    assert score.item() == valid.item() == 1


def test_exact_vote_moments_required():
    a, b = Q(2, 3), Q(1, 3)
    assert triple_interval((1, a, a), (a, a, b)) == (b, b)
    with pytest.raises(TypeError):
        triple_interval((1, float(a), float(a)), (float(a), float(a), float(b)))
    assert admission(iter([Q(1, 2)]*3), iter([Q(1, 4)]*3), Q(1, 3)) == (Q(1, 4),)*2
