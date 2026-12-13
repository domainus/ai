from fractions import Fraction as Q
from math import erf, log, prod, sqrt

import numpy as np

from research.llm_rsi.phase3 import chain_bound as b, tracking as t


def test_uniform_score_and_fixed_latitude_transport():
    def moment(n, dim):
        if n % 2:
            return Q(0)
        return prod(Q(2*i-1, dim+2*i-2) for i in range(1, n//2+1))

    for d in (3, 4, 15, b.D):
        for k in range(1, 8):
            for m in range(12):
                # Test integration against density proportional to 2+(x.v)^m.
                raw = 2*moment(2*k, d)+moment(2*k+m, d)
                prev = 2*moment(2*k-2, d)+moment(2*k-2+m, d)
                grad = m*(moment(2*k-2+m, d)-moment(2*k+m, d))
                assert (d+2*k-2)*raw == (2*k-1)*prev + grad
        # Vary b in the derivative formula on the sphere perpendicular to Y.
        for n in range(1, 24):
            f = moment(n+1, d-1)
            assert n*(moment(n-1, d-1)-f) == (d-2)*f


def test_score_variance_and_interpolated_minimum():
    rng = np.random.default_rng(1230)
    for d in (3, 5, 29):
        a = rng.normal()
        x = rng.normal(size=d)
        x /= np.linalg.norm(x)
        # v is the first basis vector. Columns are tangent derivatives.
        jac = a*x[0]*np.eye(d)[:, 1:]
        jac[0] += a*x[1:]
        cov = d*jac.T@jac
        assert abs(np.trace(cov) - d*a*a*(1+(d-2)*x[0]**2)) < 1e-10
        assert abs(np.linalg.eigvalsh(cov)[-1] - d*a*a) < 1e-10
        for rho in (Q(1, 3), Q(7, 8)):
            for i in (Q(0), Q(1, 20), Q(99)):
                factor = (1-rho**2)*i*d*d/((d-1)*(d-2))
                opt = rho/(1+factor)
                bound = i/(d-1)+Q(d-2, d-1)*rho**2*i/(1+factor)
                for y in (opt, rho, -rho):
                    raw = i*(1+(d-2)*y*y)/(d-1)+(d-2)**2*(rho-y)**2/((1-rho**2)*d*d)
                    assert raw >= bound and (y != opt or raw == bound)


def test_rotation_with_the_same_vector_innovations():
    rng = np.random.default_rng(23)
    for d in (3, 9, 32):
        for x in (-1., -.33, 0., .9, 1.):
            v, base = np.eye(d)[:2]
            probe = x*v + sqrt(1-x*x)*base
            for a in (-2., .5, 1., t.A0):
                z = rng.normal(size=d)
                j = probe + t.A0*(a*(v@probe)*v + z/sqrt(d))
                turn = rng.normal(size=d)
                turn[0] = 0.
                turn /= np.linalg.norm(turn)
                new_axis = (v + turn)*t.HALF
                exact = (j@new_axis)/np.linalg.norm(j)
                y = t.rotate(x, a, t.A0, d, z[0], z[1], z[2:]@z[2:],
                             (turn[1:]@j[1:])/np.linalg.norm(j[1:]))
                assert abs(exact-y) < 1e-12


def test_neighbour_costs_and_information_constants():
    rng = np.random.default_rng(873)
    for d in (3, 9, 16):
        v, h = (rng.normal(size=i) for i in (d, 2*d))
        v /= np.linalg.norm(v)
        h /= np.linalg.norm(h)
        probe = np.ones(d)/sqrt(d)
        r = (probe@v)**2
        g = rng.choice([-1., 1.], size=2*d)/sqrt(2*d)
        others = g - 2*np.diag(g)
        for clip in (.5, 6., 8.):
            z = np.clip(8*(h@g), -clip, clip)
            residual = np.clip(8*(others@h), -clip, clip) - z
            assert d*r*(residual@residual)/2 <= 64*r + 1e-12
        assert abs(d*32*r*r*((g-others)**2).sum() - 128*d*r*r) < 1e-10
    for t0 in np.linspace(.01, .999, 40):
        p, q = 1+t0, 1-t0
        assert (p*log(p)+q*log(q))/2 <= (p-q)*log(p/q)/8


def test_calibration_and_pilot_from_raw_diagnostics():
    rng = np.random.default_rng(95)
    d, q, length = 32, 19, 51
    g = rng.choice([-1., 1.], size=2*d)/sqrt(2*d)
    r = rng.beta(.5, (d-1)/2, size=11)
    noise = rng.normal(size=(len(r), q, 2*d))
    mean = (8*r[:, None, None]*g + noise/sqrt(d)).mean(axis=1)
    gold = d/8*np.sqrt(np.maximum(0, (mean*mean).sum(1)-2/q))
    raw = noise.sum(1)/sqrt(q)
    z = raw@g
    w = t.pilot(d*r, d, q, z, (raw*raw).sum(1)-z**2)
    np.testing.assert_allclose(w, gold, atol=1e-12)
    truth = 8*(r@w)/sqrt(2*d)
    noise_sd = np.linalg.norm(w)/sqrt(d*(length-q))
    assert abs(t.strength(d*r, w, d, length-q) - truth/noise_sd) < 1e-12
    assert t.strength(d*r, np.zeros_like(w), d, length) == 0
    assert abs(erf(.4769362762044699)-.5) < 1e-14


def test_exact_finite_certificate_and_fixed_points():
    assert b.certificate() == dict(five_upper_1e10=77955174, eight_lower_1e10=9640487474,
                                   ten_lower_1e10=9956593876)
    for a in (1.1, 3., 32.):
        r = t.optimal(a)
        assert 0 < r < .5
        assert abs(a*(1-r)*(.5-r)-.5) < 1e-12
        step = sqrt(a)*(1-r)
        h = (1+sqrt(a)*step)**2
        assert abs(.5*h*r/(1+step**2+(h-1)*r)-r) < 1e-14
    assert abs(t.stationary(.5)-8/3) < 1e-12


def test_repeatable_small_chain():
    def sample():
        return np.stack(list(t.links(41, 3, 4, 32, np.random.default_rng(571))))

    x = sample()
    assert x.shape == (6, 2, 32)
    assert np.array_equal(x, sample())
    assert (np.abs(x) <= 1).all()
    assert (x[:, 0] >= 0).all()
    wrong = (1-x[:, 1])*41/2
    np.testing.assert_allclose(wrong, np.rint(wrong), atol=1e-12)
