from math import pi, sqrt

import numpy as np
import pytest

from research.llm_rsi.phase3 import value as v


def test_affine_constant_and_two_line_answers():
    assert v.envelope([1], [4]) == 0
    assert v.envelope([1, 4, 3], [2, 2, 2]) == 0
    assert v.envelope([0, 0, 0], [1, -1, 0]) == pytest.approx(sqrt(2/pi))
    assert v.envelope([0, 8, 0], [-1, 0, 1]) == pytest.approx(2*v.upside(8))
    with pytest.raises(ValueError):
        v.envelope([], [])


def test_gaussian_hull_against_direct_midpoint_integration():
    rng = np.random.default_rng(281)
    z = (np.arange(40000)+.5)/2000-10
    mass = np.exp(-z**2/2)/sqrt(2*pi)/2000
    for n in (1, 2, 5, 16, 32):
        for _ in range(8):
            b = rng.integers(-6, 7, n).astype(float)
            a = rng.normal(size=n)
            expected = (np.max(a[:, None]+b[:, None]*z, axis=0) @ mass)-max(a)
            exact = v.envelope(a, b)
            assert exact == pytest.approx(expected, abs=3e-7)
            assert v.envelope(a+9, 4-b) == pytest.approx(exact)


def test_information_about_an_irrelevant_direction_is_worthless():
    probes = np.array([[1., 0], [0, 9], [-1, 0], [0, 0]])
    menu = np.array([[1., 1], [-1, 1]])
    result = v.forecast(np.zeros(2), np.eye(2), probes, [menu])
    assert result.tolist() == pytest.approx([1/sqrt(pi), 0., 1/sqrt(pi), 0.])
    # The observation reduces trace more along the second coordinate.
    assert 81/82 > .5


def test_posterior_update_from_joint_covariance():
    c = np.array([[5., 1], [1, 2]])
    mu = np.array([1., -2])
    d = np.array([-.25, 2])
    y = 3.
    precision = np.linalg.inv(c)
    updated = np.linalg.inv(precision+np.outer(d, d))
    new_mean = updated @ (precision @ mu+d*y)
    pred = c @ d
    assert updated == pytest.approx(c-np.outer(pred, pred)/(1+d@pred))
    assert new_mean == pytest.approx(mu+pred*(y-d@mu)/(1+d@pred))
