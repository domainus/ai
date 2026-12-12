"""Independent checks of the first-transition exposure and projection laws."""

from fractions import Fraction as F
from itertools import product
import json
from math import comb, prod
from pathlib import Path

import pytest
import sympy as sp

from research.llm_rsi.dependence.moments import POS, distribution
from research.llm_rsi.dependence.panels import ROBUST, rate
from research.llm_rsi.exploration import law
from research.llm_rsi.law import Channel, PERFECT


def test_certificate_and_joint_feasibility():
    witness = json.loads(Path(law.__file__).with_name("certificate.json").read_text())
    for group, channel in (("registered", ROBUST), ("rate_box", law.WORST)):
        assert json.loads(json.dumps(law.case(channel))) == witness[group]
        eta = law.max_exploration(F(999, 1000), channel)
        assert law.projection(F(999, 1000), eta, 8, channel)[0] == F(999, 1000)
        assert law.success_bounds(law.exposure(0, eta, 9, channel)[0])[1] < law.TARGET
        assert law.success_bounds(law.exposure(0, eta, 10, channel)[0])[0] > law.TARGET


def test_direct_enumeration_and_rounding():
    for p, eta, n in product((0, F(2, 3), 1), (0, F(1, 2), 1), range(1, 5)):
        q = p*(1-eta)+F(eta, 8)
        outcomes = (q*ROBUST.a, (1-q)*ROBUST.f, q*(1-ROBUST.a), (1-q)*(1-ROBUST.f))
        hit = accept = 0
        for seq in product(range(4), repeat=n):
            mass = prod(outcomes[i] for i in seq)
            first = next((i for i in seq if i < 2), None)
            hit += mass * (first == 0)
            accept += mass * (first is not None)
        assert (hit, accept) == law.exposure(p, eta, n)[:2]
        lo, hi = law.success_bounds(hit, 9, 4, 3)
        exact = sum(comb(9, k)*hit**k*(1-hit)**(9-k) for k in range(4, 10))**3
        assert lo <= exact <= hi and hi-lo <= F(3, 10**22)


def test_sharing_and_panel_counterexamples():
    # One coin for all eight proposals, instead of an independent one per proposal.
    hit = law.exposure(0, 1, 8)[0]/2
    lo, hi = law.success_bounds(hit)
    assert F(72095, 100000) < lo < hi < F(72096, 100000)
    # The same first two moments do not fix the threshold to eight decimals.
    other = distribution(195, POS, F(1, 200), (174, 177, 193))
    verifier = Channel(0, rate(other), 0, ROBUST.f)
    eta = F(49158283, 10**8)
    assert law.success_bounds(law.exposure(0, eta, 8, verifier)[0])[1] < law.TARGET
    assert law.success_bounds(law.exposure(0, eta, 8)[0])[0] > law.TARGET


def test_error_recurrence_symbolically():
    p, a, f, beta, alpha, eta, h, series = sp.symbols("p a f beta alpha eta h S")
    q = (1-eta)*p+eta*h
    z = q*a+(1-q)*f
    denom = beta+1-alpha+alpha*z*series
    new = (beta*p+1-alpha+alpha*a*q*series)/denom
    c = (1-alpha+alpha*series*((a-f)*q+f*eta))/denom
    b = (1-h)*alpha*series*f*eta/denom
    assert sp.cancel(1-new-(1-c)*(1-p)-b) == 0
    assert sp.expand((a*q-z*p)-(a-f)*p*(1-p)-eta*(h-p)*(a*(1-p)+f*p)) == 0


def test_contraction_bounds_at_endpoints():
    for p, v, alpha, eta, beta, n in product(
        (F(1, 80), F(1, 8), F(9, 10), 1), (PERFECT, ROBUST, Channel(0, F(1, 7), 0, F(1, 8))),
        (0, F(1, 2), 1), (0, F(1, 3), 1), (F(1, 1000), F(2), F(1000)), (1, 8)
    ):
        new, c, b = law.projection(p, eta, n, v, alpha=alpha, beta=beta)
        floor = min(p, F(1, 8))
        s, d = 1/(1+beta), (v.a-v.f)*floor
        mass = F(7, 8)*s*alpha*v.f*eta
        assert floor <= new <= 1 and d*s <= c <= s and mass <= b <= mass/d
    assert law.projection(0, 0, 8, PERFECT) == (0, 0, 0)
    assert law.projection(0, 1, 8)[0] > 0
    assert law.projection(F(999, 1000), F(1, 2), 8)[0] < F(999, 1000)


def test_block_examples_and_invalid_inputs():
    p = F(1, 2)
    for i in range(1, 10):
        p, _, b = law.projection(p, 0, 1, PERFECT, beta=i*i)
        assert b == 0
    assert 1-p > F(1, 8)
    # With no uniform margin, s=1/2 and zero pollution can still leave positive error.
    for i in range(1, 20):
        a = F(1, (i+1)**2)
        _, c, b = law.projection(F(1, 2), 0, 1, Channel(0, a, 0, 0), beta=1)
        assert 0 < c <= a and b == 0
    for n in (0, False, -1):
        with pytest.raises(ValueError):
            law.exposure(0, 1, n)
    with pytest.raises(ValueError):
        law.projection(0, 0, 1, beta=0)
    with pytest.raises(ValueError):
        law.exposure(F(1, 2), F(1, 2), 8, Channel(0, F(1, 2), 0, F(1, 2)))
