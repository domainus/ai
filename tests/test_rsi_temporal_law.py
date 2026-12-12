"""Small exact recursions for the temporal verification boundary."""

from fractions import Fraction as Q
from itertools import product
from math import comb, prod
from pathlib import Path

import numpy as np

from research.llm_rsi.records import load
from research.llm_rsi.temporal import forecast, law


def test_pair_order_full_grade_enumeration():
    weights = [Q()]*4
    for seq in product((-1, 1), repeat=6):
        forward, backward = np.cumsum(seq), np.cumsum(seq[::-1])
        late, early = int(backward.max() > 0), int(forward.max() > 0)
        assert forward[-1] == backward[-1]
        p = prod(Q(n if x > 0 else 32-n, 32) for x, n in zip(seq, (4, 4, 13, 25, 25, 25), strict=True))
        weights[2*early+late] += p
    entry = law.joint()
    assert sum(weights) == 1 and min(weights) > 0
    assert weights == [Q(x, entry["denominator"]) for x in entry["numerators"]]
    assert weights[1]-weights[2] == Q(2179569, 4194304) > Q(35, 100)


def test_low_score_hits_and_rate_laws():
    assert load(Path(law.__file__).with_name("certificate.json")) == law.certificate()
    for word in law.ORDERS.values():
        for k in range(3):
            n, total = 1 << k, Q()
            for seq in product((-1, 1), repeat=2*n-1):
                if min(np.cumsum(seq)[n-1:]) <= 0:
                    rates = [Q(25-3*word[j % 6], 32) for j in range(len(seq))]
                    total += prod(p if z > 0 else 1-p for z, p in zip(seq, rates, strict=True))
            assert total == law.block(word, k)
    # The fair walk at powers of two: reflect after the first downcrossing.
    for k in range(1, 8):
        n = 1 << k
        stay = 0
        for j in range(n//2+1, n+1):
            h = 2*j-n
            stay += comb(n, j)*sum(comb(n-1, r) for r in range(max(0, (n-h)//2), min(n, (n+h)//2)))
        assert law.block(law.STEADY, k) == 1-Q(stay, 2**(2*n-1))


def test_batch_coupling_and_conditional_drift():
    for c in range(8):
        a, f = Q(7, 8), Q(25-3*c, 32)
        prev = None
        for i in range(-20, 21):
            p = 1/(1+Q(64, 65)**i)
            q = p*a+(1-p)*(1-f)
            assert q == a-(a+f-1)*(1-p) and Q(7, 32) <= q <= Q(7, 8)
            if prev is not None:
                old_p, old_q = prev
                assert q >= old_q
                if i <= 0:
                    assert q-old_q >= (a+f-1)*old_p*(Q(65, 64)-1)/2
            prev = p, q
    # A joint law with exactly the same marginal signs and a different forced-walk minimum.
    for i in range(1, 20):
        d = Q(1, 2*i)
        joint = {(1, 1): d, (-1, 1): (1-d)/2, (1, -1): (1-d)/2}
        assert sum(joint.values()) == 1
        for pos in (0, 1):
            assert sum(pair[pos]*p for pair, p in joint.items()) == d
        assert all(sum(z) >= 0 for z in joint) and ((1-d)/2)**2 > 0


def test_pair_projection_and_conditional_variance():
    # Verify the derivative of a smoothed test function against the extra fair bit identity.
    for k in range(13):
        for values in ([int(x > k//2) for x in range(k+2)], [x*x for x in range(k+2)]):
            diff = sum(Q(comb(k, j), 1 << k)*(values[j+1]-values[j]) for j in range(k+1))
            score = [Q(4*j, k+1)-2 for j in range(k+2)]
            probs = [Q(comb(k+1, j), 1 << (k+1)) for j in range(k+2)]
            assert diff == sum(p*x*y for x, p, y in zip(score, probs, values, strict=True))
            assert sum(x*x*p for x, p in zip(score, probs, strict=True)) == Q(4, k+1)
        assert sum(comb(k, j)*Q(3**(k-j), 4**k*(j+1)) for j in range(k+1)) <= Q(4, k+1)


def test_finite_forecast_roundoff_and_sufficient_counts():
    for d, w in enumerate(forecast.POWER):
        assert int(w) <= forecast.UNIT*Q(64, 65)**d < int(w)+1
    assert 8*forecast.UNIT < 2**63 and Q(8*184*6, forecast.UNIT) < Q(1, 10**8)
    for arm in forecast.ARMS:
        for size in (176, 184):
            x = forecast.simulate(arm, size, 64, np.random.default_rng(110))
            row = forecast.outcomes(x, size)
            assert 0 < row["mass"] < 1 and 0 <= row["lead"] <= 1
            assert x["hist"].shape == (64, 6, 2, 8)
            x["score"][0, 0] += 1
            with np.testing.assert_raises(ArithmeticError):
                forecast.outcomes(x, size)


def test_error_budgets_and_zero_mean_endpoints():
    from math import isqrt
    # Both the rounded simulation and the exact-ticket experiment report binary64 means.
    eps = Q(1, 2**52)
    # (1-eps)^n >= 1-n*eps, so its inverse is at most 1/(1-n*eps).
    rounding = sum(1/(1-n*eps)-1 for n in (32772, 289))
    assert rounding+Q(8*1105, forecast.UNIT) < Q(1, 10**8)
    assert forecast.POWER.min() > 0
    for k in range(1, 16):
        n = 2**k
        m = k*(isqrt(n-1)+1)
        if 2*m <= n:
            assert m*m >= k*k*n
    # Pairing signs with opposite biases makes the endpoint symmetric.
    plus = [Q(1, 4), Q(3, 4)]
    minus = plus[::-1]
    law_at_end = [Q(1)]
    for count in range(1, 8):
        for coins in (plus,)*count+([Q(1, 2)]*2,)*(9-count)+(minus,)*count:
            a, b = coins
            law_at_end = [a*x+b*y for x, y in zip(law_at_end+[0], [0]+law_at_end, strict=True)]
        assert law_at_end == law_at_end[::-1] and sum(law_at_end) == 1
        assert sum(law_at_end[:(len(law_at_end)+1)//2]) >= Q(1, 2)
