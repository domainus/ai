"""Independent small finite sums for the public self-weighting experiment."""
from itertools import product
from math import pi

import numpy as np
import pytest

from research.llm_rsi.phase3 import gradient_tape as gt, gradient_rule as rule


def matrix(p):
    return np.array([[(-1)**((i & j).bit_count()) for i in range(p)] for j in range(p)])


def test_aggregate_uses_distinct_reports():
    h = np.arange(-2., 6.)
    x, _ = gt.draw(7, gt.channel(45, 3, 3), 4, 5, 3, .8)
    score = np.zeros(8)
    direct = 0.
    for z, g in zip(x.flags, x.gradients, strict=True):
        for i in range(len(z)):
            for j in range(len(z)):
                if i != j:
                    term = h[z[j]]*(g[i]@g[j])/80
                    score += matrix(8)[z[i]]*term
                    direct += h[z[i]]*term
    e = x.edges()
    assert np.allclose(e.update(h), score)
    assert e.objective(h) == pytest.approx(direct)
    assert e.objective(h) == e.objective(-h)
    assert np.allclose(e.update(-h), -score)
    # Including the diagonal adds a copy of the present rule even for noise.
    e.gram[:, np.arange(5), np.arange(5)] = (x.gradients**2).sum(-1)
    assert e.objective(h) > direct


def test_variance_by_enumerating_every_three_report_set():
    # Unit second moments, conditional mean f(z)/2 along e1. No normal sampling.
    f = np.array([1., -1.])
    left, right = np.array([1., -2.]), np.array([1., 3.])
    law = [(z, np.array([x, y]), (2+f[z]*x)/16)
           for z, x, y in product(range(2), (-1, 1), (-1, 1))]
    mu = second = total = 0.
    for batch in product(law, repeat=3):
        mass = np.prod([p for _, _, p in batch])
        value = sum(left[z]*right[w]*(x@y)/6 for i, (z, x, _) in enumerate(batch)
                    for j, (w, y, _) in enumerate(batch) if i != j)
        mu += mass*value
        second += mass*value**2
        total += mass
    assert total == 1
    predicted = gt.moments(2, 3, 1, np.sqrt(pi/8), left, right, f)
    assert predicted == pytest.approx((mu, second-mu**2))


def test_panel_independence_and_signed_signal():
    for votes in (3, 5, 7, 9):
        f = gt.channel(9201, 10, votes)
        assert f.mean() == gt.bias(votes)
        mag = np.abs(gt.transform(f))/len(f)
        assert mag.max() == gt.bias(votes)
        assert (mag == mag.max()).sum() >= votes
    with pytest.raises(ValueError):
        gt.channel(5, 7, 9)


def test_linear_solve_and_interventions():
    p = 32
    f = gt.channel(123, 5, 5)
    a, _ = gt.draw(1234, f, 9, 13, 5, .9)
    e = a.edges()
    h = rule.spectral(e, p)
    assert h.mean() >= 0
    assert np.allclose(gt.transform(e.update(h))/p, h*e.objective(h)/p)
    paths = [rule.candidates(e, p, 5, mode) for mode in ("self", "first", "static")]
    assert all(np.array_equal(path[1], paths[0][1]) for path in paths)
    assert not np.allclose(paths[0][2], paths[1][2])
    for i, config in enumerate(rule.VARIANTS[1:], 2):
        for j, source in ((1, 1), (2, 0)):
            assert np.allclose(paths[j][i], rule.project(e.update(paths[j][source]), 5, *config))
    assert np.allclose(np.mean(np.array(paths)**2, axis=-1), 1.)
