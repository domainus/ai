"""Pure independent enumeration of empirical slates and error-only tails."""

from fractions import Fraction as F
from itertools import product
import json
from math import comb, prod
from pathlib import Path

import numpy as np
import pytest

from research.llm_rsi.hazard import certificate as cert, first_change
from research.llm_rsi.law import Channel


def test_registered_bounds():
    checked = cert.certificate()
    assert json.loads(json.dumps(checked)) == json.loads(Path(cert.__file__).with_suffix(".json").read_text())
    assert checked["barriers"]["cF"][64] < 1 < checked["barriers"]["cF"][65]
    assert checked["first_exposure"][7]["joint"] == pytest.approx(.97578004726468, abs=1e-12)
    assert checked["first_exposure"][8]["joint"] == pytest.approx(.99652336530345, abs=1e-12)
    for n in cert.WIDTHS:
        a, f = cert.P*cert.ROBUST.a, (1-cert.P)*cert.ROBUST.f
        assert cert.first_change(n) == f*(1-(1-a-f)**(n*7))/(a+f)


def test_first_admission_and_mixture_by_enumeration():
    v = Channel(0, F(4, 5), 0, F(1, 10))
    for n, p in product(range(1, 5), (F(0), F(1, 3), F(1))):
        probs = [p*v.a, p*(1-v.a), (1-p)*v.f, (1-p)*(1-v.f)]
        expected = [0, 0, 0]
        for candidates in product(range(4), repeat=n):
            first = next((x for x in candidates if x%2 == 0), None)
            k = {None: 1, 0: 2, 2: 0}[first]
            expected[k] += prod(probs[i] for i in candidates)
        assert cert.slate(p, n, v) == tuple(expected)
    for n in (1, 3):
        masses = cert.slate(F(1, 16), n)
        for b in (1, 3, 5):
            passed = sum(prod(masses[k] for k in votes) for votes in product(range(3), repeat=b)
                         if 10*(sum(votes)-b) >= b)
            assert passed == cert.first_exposure(n, b)


def test_true_empirical_drift_and_normalized_variance():
    v = Channel(0, F(4, 5), 0, F(1, 10))
    for t, n, b, c, p in product((1, 17), (1, 3), (1, 4), (F(1, 4), F(10)), (F(1, 100), F(1, 2), F(9, 10))):
        bad, skip, good = cert.slate(p, n, v)
        moments = [F(0), F(0), F(0)]
        for k in range(b+1):
            for u in range(k+1):
                chance = comb(b, k)*comb(k, u)*bad**(k-u)*good**u*skip**(b-k)
                next_p = (t*b*p+c*u)/(t*b+c*k)
                assert 0 < next_p < 1 and abs(next_p-p) <= c/(t+c)
                for j in range(3):
                    moments[j] += chance*next_p**j
        assert moments[0] == 1
        assert moments[1]-p >= c/(t+c)*(v.a-v.f)*p*(1-p)
        assert moments[2]-moments[1]**2 <= c**2*(n+1)*p/t**2
        growth = moments[1]/p
        assert moments[2]/growth**2-p**2 <= c**2*(n+1)*p/t**2


def test_forced_error_law_and_jensen_tail():
    f, p, n, b, c = F(1, 4), F(1, 5), 2, 2, F(3)
    rate = 1-(1-f)**n
    total, survival = 0, F(0)
    for ks in product(range(b+1), repeat=4):
        x, mass, all_wrong = p, F(1), F(1)
        for t, k in enumerate(ks, 1):
            all_wrong *= (1-x)**(b*n)
            mass *= comb(b, k)*rate**k*(1-rate)**(b-k)
            x /= 1+c*k/(b*t)
        total += mass
        survival += mass*all_wrong
    assert total == 1
    assert survival > (1-p)**(4*b*n)
    u, acc = F(1), 0
    for t in range(1, 50):
        nxt = u*(1-c*rate/(t+c))
        assert (t+c-1)*u-(t+c)*nxt == (c*rate-1)*u
        acc += u
        u = nxt
    assert acc < c/(c*rate-1)


def test_raw_first_change_and_adaptive_examples(monkeypatch):
    # Distinct initial switch can make the branch reached only after an actual first success risky.
    assert 1*(1-(1-F(1, 2))) < 1 < 4*(1-(1-F(1, 2)))
    assert (1+2*F(1, 2))*F(1, 2) == 1 < 3*F(1, 2)
    known = np.array([0, -1, 421, -421, -455, 455], dtype=np.int16)
    monkeypatch.setattr(first_change, "TRIALS", len(known))
    assert [r["wrong_first"] for r in first_change.analyze(known)["checks"]] == [1, 2, 2, 3]
    with pytest.raises(ValueError):
        first_change.analyze(np.full_like(known, -32768))
    assert np.array_equal(first_change.simulate(5), first_change.simulate(9)[:5])


def test_correct_first_row_can_reduce_deep_accuracy():
    # A true pair at logits +5 at t=0 and all logits equal deeper in the program.
    # Both settings use the same offset, calibrated to 90% at t=0.
    valid = np.arange(16) % 8 == 0
    target = np.where(valid, .45, .1/14)
    first = valid*5.
    bias = np.log(target)-first
    mass = lambda x: np.exp(x[valid]).sum()/np.exp(x).sum()
    assert mass(first) > .95 and mass(first+bias) == pytest.approx(.9)
    assert .057 < mass(bias) < .058 < mass(np.zeros(16))
