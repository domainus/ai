from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from math import comb, lcm
from types import SimpleNamespace

import pytest

from research.llm_rsi.phase3.shuttle_repairs import conditional, marginal, unrank


def test_primal_decoder_and_adverse_law_agree_exactly():
    for m in range(1, 9):
        sizes = [comb(m, j) for j in range(m+1)]
        for k in sorted({1, 2, m, 2**m//2, 2**m-1, 2**m}):
            for e in (Q(0), Q(1, 2*m), Q(1, 7), Q(1, 4), Q(1, 2)):
                plan = marginal(m, k, e)
                p = plan.inclusion
                mu = m*e
                assert all(0 <= v <= 1 for v in p) and sum(a*b for a, b in zip(sizes, p)) == k
                # Enumerate extreme weight laws. At most two shells are needed.
                candidates = [p[i] for i in range(m+1) if i <= mu]
                for i, j in combinations(range(m+1), 2):
                    if i <= mu <= j:
                        candidates.append(((j-mu)*p[i]+(mu-i)*p[j])/(j-i))
                assert min(candidates) == plan.value
                law = [sum(w/sum(sizes[:r+1]) for r, w in plan.balls if z.bit_count() <= r)
                       for z in range(2**m)]
                assert min(law) >= 0 and sum(law) == 1
                assert all(sum(law[z] for z in range(2**m) if z >> i & 1) == e for i in range(m))
                assert sum(sorted(law, reverse=True)[:k]) == plan.value
                iid = [e**z.bit_count()*(1-e)**(m-z.bit_count()) for z in range(2**m)]
                assert sum(sorted(iid, reverse=True)[:k]) == conditional(m, k, e).value >= plan.value


def test_systematic_list_has_exact_inclusion_and_no_duplicates():
    for m in range(1, 7):
        for j in range(m+1):
            assert [unrank(m, j, i) for i in range(comb(m, j))] == [
                z for z in range(2**m) if z.bit_count() == j]
        for method in (conditional, marginal):
            for k in (1, m, 2**m-1, 2**m):
                plan = method(m, k, Q(1, 4))
                scale = lcm(*(p.denominator for p in plan.inclusion))
                counts = Counter()
                y = 2**m-1
                for u in range(scale):
                    def fixed(n):
                        assert n == scale
                        return u

                    result = list(plan.draw(y, SimpleNamespace(randrange=fixed)))
                    assert len(result) == len(set(result)) == k
                    counts.update(i ^ y for i in result)
                assert all(counts[z] == scale*plan.inclusion[z.bit_count()] for z in range(2**m))


def test_one_expected_error_and_a_fixed_retry_budget():
    for m in (2, 3, 8, 16, 64, 128):
        assert marginal(m, 1, Q(1, m)).value == Q(1, m+2)
        assert conditional(m, 1, Q(1, m)).value == Q(m-1, m)**m
    assert marginal(64, 16, Q(1, 64)).value == Q(8, 33)
    with pytest.raises(ValueError):
        marginal(3, 9, Q(1, 8))
