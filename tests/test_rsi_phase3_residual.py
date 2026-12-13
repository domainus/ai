"""Conditional calibration checks independent of any public result files."""
from fractions import Fraction as Q
from itertools import product

import numpy as np
import pytest

from research.llm_rsi.phase3 import residual as r, residual_trial as trial


def test_crossover_and_damping():
    for g, lower in [(3, 42359), (4, 13603), (5, 3005)]:
        assert Q(lower, 100000)**2 < r.crossover(g) < Q(lower+1, 100000)**2
        for s in [Q(3, 250), Q(1, 25), Q(1, 10)]:
            raw, damped = [], []
            for x in (r.pair(g), r.pair(g, True)):
                raw.append(x["bias"]+s*s*x["penalty"])
                damped.append(x["zero"]-x["slope"]**2/(x["quadratic"]+s*s*x["penalty"]))
            assert (raw[0] > raw[1]) == (g == 5 and s > Q(3, 250))
            assert damped[0] < damped[1]
    with pytest.raises(ValueError):
        r.crossover(1)


def test_nondiagonal_fourth_moments():
    # Three-point iid quadrature matches the first four Gaussian moments.
    a = np.array([[1., .2], [.4, .7]])
    b = np.array([[1.1, .7], [-.1, 2.]])
    t = np.array([[1., 1.], [.7, -.2]])
    t = t/np.sqrt(r.norm2(t))
    f = np.array([[.1, .1], [1., .25]])
    losses, prob = [], []
    for values in product([-1, 0, 1], repeat=4):
        w = np.sqrt(3/2)*np.reshape(values, (2, 2))
        y = t@a+.31*w
        after = r.advance(b, f, t, y)
        losses.append(r.norm2(np.eye(2)-after@a))
        prob.append(4**values.count(0)/6**4)
    mean = np.dot(losses, prob)
    var = np.dot((losses-mean)**2, prob)
    np.testing.assert_allclose(r.moments(a, b, f, t, .31), (mean, var), rtol=1e-12)


def test_optimality_and_polar_equality():
    rng = np.random.default_rng(64167)
    for d in (2, 4, 7):
        a, b, t = np.eye(d)+.21*rng.normal(size=(3, d, d))
        root = r.shape(b)
        full = r.shape(b, 1)
        t /= np.sqrt(r.norm2(t))
        np.testing.assert_allclose([r.norm2(root), r.norm2(full)], 1.)
        f = r.oracle_multiplier(a, b, root, .2)
        best = r.moments(a, b, f, root, .2)[0]
        scores = [r.moments(a, b, f, u, .2)[0]
                  for u in [np.eye(d), full, b/np.sqrt(r.norm2(b)), t]]
        np.testing.assert_allclose(scores[:3], scores[0])
        assert min(scores) > best
        for v in .1*rng.normal(size=(24, d, d)):
            assert r.moments(a, b, f+v, root, .2)[0] > best


def test_zero_noise_and_matched_first_step():
    a, _, _ = trial.setup(1)
    b = np.eye(len(a))
    for g in range(1, 7):
        t = r.shape(b)
        b = r.advance(b, b, t, t@a)
        np.testing.assert_allclose(b, trial.setup(g)[1])
    data = np.stack([a, a[::-1, ::-1]])
    first = [trial.run(data, .024, 65174, arm)[:, 0]
             for arm in ("start", "first", "uniform", "full", "root")]
    np.testing.assert_allclose(first, np.broadcast_to(first[0], (5, 2)))
    np.testing.assert_allclose(trial.run(data, 0., 65174, "known"), 0., atol=1e-26)
