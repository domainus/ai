from itertools import product

import numpy as np
import pytest

from research.llm_rsi.phase3 import flags as f


def test_conditional_optimum_and_balance():
    a, b = .45, .23
    for n in range(1, 8):
        target = np.full(n, a)
        best = f.weights(a, b, n, n%2)[2]
        for signs in product((-1, 1), repeat=n):
            g = np.array(signs)*b
            cov = np.eye(n)*(1-a*a-b*b)+np.outer(target, target)+np.outer(g, g)
            oracle = np.linalg.solve(cov, target)
            p, q, value = f.weights(a, b, n, sum(signs))
            np.testing.assert_allclose(oracle, np.where(g > 0, p, q))
            assert oracle@target == pytest.approx(value)
            assert value <= best+1e-12


def test_relaxation_and_forecasts():
    assert f.envelope([.5], [1.], 2) == pytest.approx(.5/2+.25*2/3)
    assert f.envelope([.5], [0.], 2) == 0.
    rows, bound = f.forecast()
    np.testing.assert_allclose(rows[1], [.47803, .61321, .63003], atol=5e-6)
    assert max(map(max, rows)) <= bound <= .63232


def test_unused_bank_is_ignored():
    records = np.array([[[[1.], [3.], [4.], [5.]], [[0.], [0.], [2.], [6.]]]])
    for x in (0., 100.):
        records[0, 0, 1:3] = x
        records[0, 1, [0, 3]] = x
        count, sums = f.collect(records, "switch")
        np.testing.assert_array_equal(count, [[2, 1]])
        np.testing.assert_array_equal(sums[..., 0], [[6., 2.]])
