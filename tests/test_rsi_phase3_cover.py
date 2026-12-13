from itertools import combinations

import numpy as np
import pytest

from research.llm_rsi.phase3 import cover_opt as opt, cover_family as cf


def test_exact_all_widths():
    rng = np.random.default_rng(34)
    for n in (0, 1, 3, 7, 8, 9, 16, 23, 32):
        for k in range(6):
            for _ in range(20):
                matrix = rng.random((8, n)) < rng.random()
                out, visited = opt.exact(matrix, k)
                brute = any(matrix[list(ids)].any(0).all() for ids in combinations(range(8), k))
                assert visited > 0 and brute == (out is not None)
                if brute:
                    assert cf.check(matrix, k, out)
                maximum, ids = opt.best_four(matrix)
                assert maximum == matrix[list(ids)].any(0).sum() >= opt.greedy(matrix, 4)[0]
    with pytest.raises(ValueError):
        opt.exact(np.zeros((2, 2)), 1)


def test_constructive_matrices_and_recheck_every_heuristic():
    inputs = np.stack([cf.pool(i, 4, jitter=2, kind=i % 3) for i in range(24)])
    assert all(opt.exact(m, 4)[0] is not None for m in inputs)
    for w in cf.candidates(10):
        ok, misses, selections = cf.run(inputs, 4, w, 123)
        for m, valid, errors, ids in zip(inputs, ok, misses, selections, strict=True):
            assert cf.check(m, 4, ids.tolist()) == valid
            assert errors == (~m[ids].any(0)).sum()
            assert not cf.check(m, 4, [-1])
