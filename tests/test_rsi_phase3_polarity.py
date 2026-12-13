"""Exhaust the raw binary experiments independently of the count reduction."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

import torch

from research.llm_rsi.phase3 import polarity as p, reflex as r, polarity_check as check

SIGNS = (1, -1)


def likelihood(mix, c, y, t):
    a, b = mix
    total = Q()
    for m, prior in ((Q(98,100), a), (Q(54,100), b), (Q(), 100-a-b)):
        for s, mass in ((1, Q(7,10)), (-1, Q(3,10))):
            q = s*m
            total += (1+c*q)*(1+t*y*q)*mass*prior/400
    return total


def test_two_sources_even_with_unknown_mixture():
    for family in [(m,) for m in p.MIXES]+[p.MIXES]:
        table = [defaultdict(lambda:[Q(), Q()]) for _ in range(2)]
        for m, t, c, y, d, z in product(family, SIGNS, SIGNS, SIGNS, SIGNS, SIGNS):
            prob = likelihood(m, c, y, t)*likelihood(m, d, z, t)/(2*len(family))
            table[0][c*y,d*z][int(t == 1)] += prob
            table[1][c,y,d,z][int(t == 1)] += prob
        acc = [sum(max(pair) for pair in law.values()) for law in table]
        pred = [sum(x)/len(family) for x in zip(*(p.two_sources(m) for m in family))]
        assert (acc[0], acc[1]-acc[0]) == tuple(pred)


def test_sign_information_by_exhaustion():
    for i, j in ((0,0), (1,0), (0,1), (1,2), (2,2)):
        for bias in (Q(), Q(2,5)):
            coins = [Q(98,100)]*i+[Q(54,100)]*j+[bias]*(i+j)
            total = Q()
            for signs in product(SIGNS, repeat=len(coins)):
                a = b = Q(1)
                for h, e in zip(coins, signs):
                    a *= (1+h*e)/2
                    b *= (1-h*e)/2
                total += abs(a-b)/2
            assert total == p.information(i,j,bias)
    assert Q("0.9439482") < p.mixture(12, Q()) < Q("0.9439483")
    assert Q("0.9559824") < p.mixture(12, p.SIGN) < Q("0.9559825")


def test_flip_one_source_and_break_symmetry():
    data = r.panel(2112, 8, per=4, d=3, count=5)
    code = tuple(a+b for a in r.DIRECTIONS for b in r.WHEN)
    alpha = torch.linspace(-.08, .06, len(code), dtype=r.DTYPE)
    change = torch.tensor([[-1., 1., 1., -1., -1.]], dtype=r.DTYPE)
    signed = change[..., None, None]
    reverse = r.Batch(data.reports*signed, data.calibration*change, data.holdout*signed, data.target)
    w = r.solver(code, alpha, data)
    other = r.solver(code, alpha, reverse)
    torch.testing.assert_close(w[..., :3], other[..., :3])
    torch.testing.assert_close(w[..., 3:]*change, other[..., 3:])
    for mode in ("blind", "strong"):
        torch.testing.assert_close(r.derivative(code, alpha, data, mode),
                                   r.derivative(code, alpha, reverse, mode))
    biased = [check.adjusted(code, alpha, x, "prior") for x in (data, reverse)]
    assert not torch.allclose(*(w[..., :3] for w in biased))
