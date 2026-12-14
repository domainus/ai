"""Check the self-grading field with independent integration and finite differences."""

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from research.llm_rsi.phase3 import shuttle_anchor as a


def integral(x, s):
    # Integrate the probability of each winning vertex over Y above/below zero.
    def integrand(y):
        return a.density((y-x[1])/s)*ndtr((x[0]+a.H*abs(y))/s)/s

    p = [quad(integrand, 0., np.inf, epsabs=1e-14)[0],
         quad(integrand, -np.inf, 0., epsabs=1e-14)[0]]
    return p@a.VERTICES[1:]


def derivative(f, x):
    h = 1e-6
    return np.stack([(f(x+v*h)-f(x-v*h))/(2*h) for v in np.eye(2)], -1)


def test_stopped_field_is_gradient_of_minus_smoothing_cost():
    for t, s in [(2.1, .46), (0., .3), (2.8, .34), (4.6, .14)]:
        x = a.direction(t)
        j, cost, field = a.response(x, s)
        np.testing.assert_allclose(j, derivative(lambda z: integral(z, s), x), atol=2e-9)
        np.testing.assert_allclose(field, derivative(lambda z: -a.response(z, s)[1], x),
                                   atol=1e-9)
        np.testing.assert_allclose(field+1.7*j@a.GOAL, derivative(
            lambda z: 1.7*a.win(z, s)-a.response(z, s)[1], x), atol=2e-9)
        assert x@field >= 0 and cost > 0
        np.testing.assert_allclose(a.win(x, s)+a.win(x, s, upper=False), 1., atol=1e-12)


def test_price_cone_sandwich():
    for s in (.1, .3, .8):
        for t in np.linspace(-np.pi, np.pi, 401):
            x = a.direction(t)
            y = a.VERTICES[np.argmax(a.VERTICES@x)]
            gaps = y-a.VERTICES
            lengths = np.linalg.norm(gaps, axis=1)
            m = min(g@x/l for g, l in zip(gaps, lengths) if l)
            ratio = a.response(x, s)[1]/(s*a.density(m/s))
            assert 2*a.H-1e-10 <= ratio <= 2*a.L+1e-10


def test_triangle_rate_and_local_threshold():
    row = a.crossing(.05)
    assert row["cells"][0]["wins"] < 1e-60
    assert row["cells"][1]["wins"] > .999999
    assert abs(row["normalized"]-a.FACTORS[1]) < .0004
    s = row["sigma"]
    # The two incident rays terminate at the origin and a third starts there.
    finite = (a.FACTORS[0]*ndtr(a.H/(a.L*s)) +
              2*a.H*a.density(0.)*ndtr(-1/s)/a.density(a.RADII[0]/s))
    assert abs(row["cells"][0]["scaled"]-finite) < 1e-9
    assert abs(finite-a.FACTORS[0]) < 1e-4
    assert a.flow(-.76, .5, 1.5, .2) < 0 < a.flow(-.74, .5, 1.5, .2)
    assert a.flow(-.9999, .5, 2., .2) > 0
