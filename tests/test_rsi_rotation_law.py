"""Independent finite checks for the semantic type and presentation results."""

from fractions import Fraction as F
from itertools import product
from math import comb, prod

import numpy as np
import pytest

from research.llm_rsi.rotation import law, trial


def test_panel_and_minimax_thresholds():
    results = law.certificate()
    assert [r["width"] for r in results["widths"]] == [7, 15, 23, 31, 40, 48, 56, 64]
    assert law.FP == F(67332992568573, 40956808134656000)
    assert law.A == F(5551981659300781, 6157265115545600)
    for m in range(1, 9):
        rates = [sum(law.rate(law.HOT if (r+i)%8 == 0 else law.COLD) for r in range(m))/m
                 for i in range(8)]
        assert sum(rates) == 8*law.FP
        assert max(rates) == 8*law.FP/m
        assert (1-max(rates))**law.safe_width(m) >= F(9, 10)
        assert (1-max(rates))**(law.safe_width(m)+1) < F(9, 10)
    for m in (0, 9, 3.5):
        with pytest.raises(ValueError):
            law.safe_width(m)


def test_exact_selected_law_including_rejected_fallback():
    for p, f, n in product((F(0), F(1, 8), F(1)), (F(0), law.FP, 8*law.FP), range(1, 5)):
        w = f*(1-p)
        probs = [law.A*p, (1-law.A)*p, w, (1-p)-w]
        total, good, accepted = 0, 0, 0
        for slate in product(range(4), repeat=n):
            probability = prod(probs[j] for j in slate)
            keep = next((j for j in slate if j%2 == 0), None)
            accepted += probability*(keep is not None)
            good += probability*((slate[0] if keep is None else keep) < 2)
            total += probability
        assert total == 1 and law.selected(p, w, n) == (good, accepted)


def test_conditional_high_error_group_drift():
    # Two equally susceptible types are combined. Other types may never pass.
    for t, b, n, c, h, low in product((1, 10), (1, 3), (1, 4), (1, 10),
                                     (F(1, 5), F(1)), (F(0), F(1, 10))):
        x, high = F(1, 3), F(1, 4)
        u = h*high+(1-h)*low
        admitted = 1-(1-u)**n
        best = high*h/u
        mean, total = 0, 0
        for k in range(b+1):
            for j in range(k+1):
                chance = (comb(b,k)*admitted**k*(1-admitted)**(b-k)
                          *comb(k,j)*best**j*(1-best)**(k-j))
                nxt = (t*b*(1-x)*h+c*j)/(t*b*(1-x)+c*k)
                assert abs(nxt-h) <= c/(t*(1-x))
                mean += chance*nxt
                total += chance
        assert total == 1 and mean-h >= c*(high-low)*h*(1-h)/(t+c)


def test_marginal_confusion_does_not_fix_two_visit_law():
    # Enumerate every prefix until two admissions, with a separate cold category.
    def visit(p, hot, t, h, n, fixed, previous):
        if t > h:
            return F(0)
        f = 8*law.FP*hot if fixed else (1-p)*law.FP
        skip = 1-law.A*p-f
        wrong = sum(skip**i*f for i in range(n))
        if previous:
            return wrong+skip**n*visit(p, hot, t+1, h, n, fixed, True)
        next_p = t*p/(t+10)
        next_hot = (t*hot+10)/(t+10)
        return (wrong*visit(next_p, next_hot, t+1, h, n, fixed, True)
                +skip**n*visit(p, hot, t+1, h, n, fixed, False))
    for p, fixed, h, n in product((F(0), F(1, 100), F(1)), (False, True), (1, 3, 5), (1, 8)):
        assert law.two_errors(fixed, p=p, h=h, n=n) == visit(p, (1-p)/8, 1, h, n, fixed, False)
    assert law.two_errors(True) > 6*law.two_errors(False)


def test_paired_trial_endpoints(monkeypatch):
    paths = np.array([[0,-1,0,-3,1], [1,-2,0,-1,0], [-1,0,0,1,-2], [0,0,0,-1,0], [-2,-1,-1,-1,-1]], np.int8)
    monkeypatch.setattr(trial, "TRIALS", 5)
    traces = np.stack((paths, paths[::-1]), axis=1)
    result = trial.analyze(traces)
    assert result["arms"]["fixed"]["hits"] == result["arms"]["rotate"]["hits"] == 2
    assert result["both"] == 2 and not result["pass"]
    traces[0, 1, 0] = -128
    with pytest.raises(ValueError):
        trial.analyze(traces)


def test_marginal_shifts_and_leakage():
    # A cyclic sequence of 64 with a uniform phase has uniform one-draw marginals.
    # For all proposals at one wrong residue, it gives exactly eight hot trials.
    f = law.FP
    assert law.pass_any(f, 64) < F(1, 10) < law.pass_any(8*f, 8)
    assert sum(law.pass_any(8*f, k) for k in (7, 8, 8, 8, 8, 8, 8, 8))/8 < F(1, 10)
    leak = F(1, 10_000)
    assert law.pass_any(f*(1-leak)+8*f*leak, 64) > F(1, 10)
    assert law.pass_any(8*f*F("0.12506871333"), 64) < F(1, 10)
    assert law.pass_any(8*f*F("0.12506871334"), 64) > F(1, 10)
    for m in range(1, 9):
        for i in range(8):
            # Place all initial wrong mass on the maximizer, with i as the valid code.
            rates = [8*f/m if (-j)%8 < m else 0 for j in range(8) if i != j]
            assert max(rates) <= 8*f/m
            if i == 0 and m == 1:
                assert max(rates) == 0


def test_secondary_bound_and_reviewer_scope():
    import json
    from math import factorial
    from pathlib import Path

    assert sum(F(6**i, factorial(i)) for i in range(16)) > 400
    assert sum(F(9**i, factorial(i)) for i in range(18)) > 4800
    result = json.loads(Path(trial.__file__).with_name("two_errors.json").read_text())
    for arm, radius in (("fixed", 340), ("rotate", 140)):
        mu = trial.TRIALS*law.two_errors(arm == "fixed")
        assert radius**2 > 12*(mu+F(radius, 3))
        assert abs(result["arms"][arm]["hits"]-mu) < radius
    for c in (5, 20):
        left, right = (law.two_errors(m, c=c) for m in (True, False))
        assert left > 5*right
        assert abs(float(left-law.two_errors(True))) < result["tolerance"]
        assert abs(float(right-law.two_errors(False))) < result["tolerance"]
