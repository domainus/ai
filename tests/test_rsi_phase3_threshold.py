from functools import lru_cache
from itertools import permutations
from math import factorial

from research.llm_rsi.phase3.threshold import missed, space, volume


def independent(n):
    rows = tuple(permutations(range(n)))
    probes = [{i for i, row in enumerate(rows) if row[t] < k}
              for k in range(1, n) for t in range(n)]

    @lru_cache(None)
    def score(ids, tests, free):
        if not tests or len(ids) < 2:
            return min(len(ids), 1 << free)
        return max(score(ids & p, tests-1, free)+score(ids-p, tests-1, free) for p in probes)

    return lambda h, k: score(frozenset(range(len(rows))), h, k-h)


def test_relaxation_matches_exhaustive_threshold_trees():
    for n in (2, 3, 4):
        brute = independent(n)
        for k in range(1, 7):
            for depth in range(k+1):
                assert factorial(n)-missed(space(n), k, depth) == brute(depth, k)
    assert volume(((0, 1), (0, 1), (0, 3))) == 0
    assert volume(((0, 2), (1, 3), (0, 3))) == 3


def test_six_thresholds_force_losses_at_29():
    assert missed(space(12), 29, 5) == 0
    assert missed(space(12), 29, 6) == 6095872
    assert missed(space(12), 29, 9) == 7520512
