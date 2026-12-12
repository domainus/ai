"""Exact public laws and small adversarial fixtures. No trial draws."""

from fractions import Fraction as Q
from itertools import combinations, product
from math import prod as int_product

import numpy as np
import pytest

from research.llm_rsi.censored import certificate as cert, evidence as e, forecast as f, routing as r
from research.llm_rsi.records import load


def test_registered_certificate():
    assert cert.certificate() == load(f.HERE/"certificate.json")
    prior = (Q(8, 15),)+(Q(1, 15),)*7
    assert cert.feasible(prior, 8) == Q(28, 45)


def test_all_small_cut_dimensions():
    # Check the fast sorted formula against the unsorted subset inequalities including zero weights.
    x = np.array(list(cert.weak(8, 8)), dtype=np.int64)
    size = r.layout(x)
    rate, miss, fill = r.allocation(x, size)
    masses = size*r.LCM
    for k in range(2, 9):
        cap = np.stack([x[:, sub].sum(1) for sub in combinations(range(8), k)], 1).min(1)
        assert (rate*(k-1) <= cap*8*r.LCM).all()
    assert (miss >= 0).all() and (fill >= 0).all()
    assert np.array_equal(miss.sum(1), rate)
    assert np.array_equal(rate[:, None]-miss+fill, 8*r.LCM*x)
    assert np.array_equal(fill.sum(1), 8*masses-7*rate)
    assert ((fill[rate < masses] > 0).sum(1) <= 6).all()
    assert set(rate.tolist()) == {0, masses}


def test_integer_routes_and_saturated_rows():
    gen = np.random.default_rng(8440)
    for d in (120, 1 << 28, r.LIMIT):
        x = gen.multinomial(d, [1/8]*8, size=512)
        x[:8] = d*np.eye(8, dtype=int)
        x[8:256] = (d//120)*np.array([64, 8, 8, 8, 8, 8, 8, 8])
        x[8:256, 0] += d-x[8].sum()
        for name in ("reveal", "spread", "same", "iid"):
            y, trace = r.sample(name, x, gen)
            assert np.all(np.sort(trace["slots"], 1) == np.arange(8))
            assert np.take_along_axis(x, y, 1).min() > 0
            counts = np.zeros_like(x)
            np.add.at(counts, (np.arange(len(x))[:, None], y), 1)
            if name == "spread":
                assert (abs(counts*d-8*x) < d).all()
                assert ((counts[8:256] > 0).sum(1) <= 5).all()
            if name == "reveal":
                rate, _, _ = r.allocation(x, d)
                assert np.array_equal(trace["digits"][:, 0] < rate, (counts > 0).sum(1) >= 7)
            if name == "same":
                assert (y == y[:, :1]).all()


def test_every_observed_cell_and_likelihood():
    groups = np.array([list(c)+[c[0]]*(8-k) for k in range(1, 9)
                       for c in combinations(range(8), k)], np.uint8)
    x = np.repeat(groups, 8, axis=0)
    z = np.tile(np.arange(8), len(groups))
    y = x == z[:, None]
    expected = np.array([[np.array_equal(row == j, marks) for j in range(8)] for row, marks in zip(x, y)])
    for arm in ("spread", "complete", "accept", "perfect"):
        C, keep, full = e.observe(arm, x, y)
        assert np.array_equal(C, expected)
        assert np.array_equal(full, np.array([len(set(row)) >= 7 for row in x]))
        target = full if arm == "complete" else y.any(1) if arm == "accept" else np.ones(len(x), bool)
        assert np.array_equal(keep, target)
        for h in range(8):
            m = e.factors(arm, 6, C, keep, np.full(len(x), h))
            likelihood = np.eye(8, dtype=int)
            if arm != "perfect":
                likelihood = 1+2*likelihood
                likelihood[:, h] += 29
            exact = expected @ likelihood.T
            assert np.array_equal(m, np.where(target[:, None], exact, 1))
    with pytest.raises(ValueError):
        e.observe("spread", x[:1], np.arange(8)[None] == 0)
    with pytest.raises(ValueError):
        e.observe("spread", x[-1:], np.zeros((1, 8), bool))


def test_large_exact_products_and_scalars():
    weights = np.array([[np.int64(2**52), np.int64(2**51), *([0]*6)]], object)
    x = e.grid(weights, np.int32(6))
    assert x.sum() == 36*2**28 and x[0, 1] == e.FLOOR+(36*2**28-8*e.FLOOR)//3
    w = e.prior(np.array([0]))
    for g in range(1, 7):
        n = 23
        w, _ = e.update("spread", g, w, np.zeros(n, int), np.zeros((n, 8), int),
                        np.ones((n, 8), bool), np.zeros(n, int))
        assert w[0, 0] == 8*int_product((7+5*j)**n for j in range(g))
        assert w[0, 1] == int_product((5+5*j)**n for j in range(g))
        assert e.grid(w, g)[0, 0] > e.grid(w, g)[0, 1]
    with pytest.raises(TypeError):
        e.grid(weights.astype(float).astype(object), 1)


def test_incomplete_information_is_not_ignorable():
    pass_1 = Q(1, 2)
    pass_2 = Q(1, 4)
    a, b = [p*Q(1, 8)+(1-p)*Q(1, 27) for p in (pass_1, pass_2)]
    assert a/(a+2*b) == Q(35, 86)


def test_forecast_reconstruction(tmp_path):
    for arm, width in product(f.FORECAST, (22, 23)):
        batch = f.simulate(arm, width, 12, np.random.default_rng(76))
        filename = tmp_path/f"{arm}_{width}.npz"
        f.save(filename, **batch)
        with np.load(filename, allow_pickle=False) as raw:
            values = f.outcomes(raw, width, arm)
        assert all(0 <= x <= 1 for x in values.values())
        if arm == "stranded":
            assert values["complete"] == 0
        batch["timeline"][0, 1, 2] += 1
        with pytest.raises(ArithmeticError):
            f.outcomes(batch, width, arm)
