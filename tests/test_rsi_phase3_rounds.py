from fractions import Fraction as Q
from math import comb, prod

import numpy as np
import pytest

from research.llm_rsi.phase3 import rounds as r, rounds_trial as trial


def test_general_rank_rotation_identities():
    rng = np.random.default_rng(3941)
    for d in range(2, 10):
        for q in range(1, d):
            w = np.linalg.qr(rng.normal(size=(d, d)))[0]
            basis = w[:, :q]
            p = basis@basis.T
            z = np.linalg.qr(rng.normal(size=(d, q)))[0]
            candidate = z@z.T
            count, lap, tangent = r.areas(p)
            np.testing.assert_allclose(count, 2*q*(d-q))
            np.testing.assert_allclose(lap, -2*d*(p-np.eye(d)*q/d), atol=1e-12)
            np.testing.assert_allclose((tangent@tangent).sum(0),
                                       (d-q)*p+q*(np.eye(d)-p), atol=1e-12)
            coord = np.sum((candidate-p)*tangent, axis=(1, 2))
            expected = 4*np.sum((basis.T@candidate@w[:, q:])**2)
            np.testing.assert_allclose(coord@coord, expected, atol=1e-12)
            loss = q-np.trace(candidate@p)
            assert expected <= 4*loss*(1-loss/q)+1e-11


def test_forced_inverse_barrier_and_pointwise_exception():
    loss = Q(1, 257)
    for sig in [Q(3, 2), Q(3)]:
        assert (63-64*loss)**2 > loss*(1-loss)*r.gain_factor(64, 1, 6, sig)
    for x in [0, 1]:
        assert Q(x+4)/(6+Q(4, 3))**2 < Q(x+12, 100)


def test_certified_separations_and_all_splits():
    for d, alpha, k, u, g, low in [
            (8192, 6, 1, 896, (3, 3), 3837),
            (8192, 6, 2, 8249, (2, 2, 2), 13723),
            (65536, 8, 3, 13258, (2, 1, 1, 2), 16006)]:
        assert max(r.finite(d, alpha, 6, j)[1] for j in range(1, k+1)) < Q(u, 100000)
        assert r.bounds(d, alpha, g)[0] > Q(low, 100000) > Q(u, 100000)
    assert r.bounds(65536, 8, (1,)*6)[0] > Q(25313, 100000)
    assert r.bounds(8192, 6, (1,)*6)[0] > Q(24087, 100000)
    for k in range(1, 7):
        splits = list(r.split(6, k))
        assert len(set(splits)) == comb(5, k-1)
        for sizes in splits:
            lo, hi = r.bounds(9, Q(3, 2), sizes)
            product = prod(1+Q(3, 2)*n for n in sizes)
            assert 0 < lo <= hi <= min(1, (3*product-1)/9)
    with pytest.raises(ValueError):
        r.bounds(1, 3, (1,))


def test_enclosing_information_roots():
    for d in [2, 5, 39, 64, 65536]:
        for u in [Q(0), Q(1, 3), Q(10**5), Q(10**11, 17)]:
            top = r.ceiling(d, u)
            assert Q(1, d) <= top <= 1 and (d*top-1)**2 >= top*(1-top)*u
            low = top-Q(3, 2**96)
            assert d*low <= 1 or (d*low-1)**2 <= low*(1-low)*u


def test_one_coupled_step_against_the_actual_vector_query():
    rng = np.random.default_rng(323)
    d, beta = 24, 7.
    x = rng.uniform(size=40)
    start = np.zeros((len(x), d))
    start[:, 0], start[:, 1] = np.sqrt(x), np.sqrt(1-x)
    z = rng.normal(size=start.shape)
    measurement = start*np.eye(d)[0]+z/np.sqrt(d*beta)

    class Fixed:
        def __init__(self):
            self.values = iter(z.T)

        def normal(self, size):
            return next(self.values)

        def chisquare(self, df, size):
            assert df == d-2
            return (z[:, 2:]**2).sum(1)

    for carry in (True, False):
        vector = carry*start+beta*measurement
        expected = vector[:, 0]**2/(vector**2).sum(1)
        np.testing.assert_allclose(trial.step(x, beta, d, Fixed(), carry), expected)


def test_two_dimensions_and_left_tail():
    assert np.isfinite(trial.step(np.linspace(0, 1, 9), 2, 2, np.random.default_rng(76))).all()
    value = trial.predict(81920, 8, 1)
    c = 1+1/49
    t = 49*c*c/81920
    assert t-3*t**2 < value*c < t-3*t**2+15*t**3
    with pytest.raises(ValueError):
        r.gain_factor(4, 3, 7, 2)
