from fractions import Fraction as Q

import numpy as np

from research.llm_rsi.phase3 import subspace as s


def test_exact_prior_factors():
    assert [s.coefficient(36, 9, 6, r) for r in (1, 4, 16, None)] == [
        Q(257, 64), Q(4883, 2016), Q(66563, 30176), Q(771, 352)]
    for d in range(3, 14):
        for q in range(1, (d+1)//2):
            values = [s.coefficient(d, q, 2, r) for r in (1, 4, 16, None)]
            assert all(x > y for x, y in zip(values, values[1:]))


def test_likelihood_decodes_and_scores_even_with_singular_second_probe():
    rng = np.random.default_rng(777)
    d, q = 7, 2
    eye = np.eye(d)
    bases = np.linalg.qr(rng.normal(size=(90, d, q)))[0]
    candidates = s.projection(bases)
    truth = candidates[0]
    maps = eye-s.DELTA*candidates
    total, losses = np.zeros_like(eye), np.zeros(len(maps))
    for t in (eye, np.sqrt(d/q)*candidates[3], s.instrument(candidates[2], q, 4)):
        np.testing.assert_allclose(np.sum(t*t), d)
        y = t@maps[0]+rng.normal(0., .2, size=(d, d))
        total += s.evidence(t, y)
        losses += np.sum((y-t@maps)**2, axis=(1, 2))
    cost = -s.DELTA*np.sum(candidates*total, axis=(1, 2))
    np.testing.assert_allclose(losses-losses[0], cost-cost[0], atol=1e-13)
    best = s.estimate(total, q)
    assert -s.DELTA*np.sum(best*total) < cost.min()
    err = np.sum(((eye+15*candidates)@maps[0]-eye)**2, axis=(1, 2))/d
    np.testing.assert_allclose(err, (225*257*q/(256*d))*s.missed(candidates, truth, q), atol=1e-13)


def test_linearized_limit_with_noisy_redesign():
    # Realized derivative in a commuting basis, before averaging over W.
    rng = np.random.default_rng(779)
    d, q = 6, 2
    p = np.diag([1., 1., 0., 0., 0., 0.])
    a = np.eye(d)-s.DELTA*p
    score, z, gram = np.zeros((3, d, d))
    design = clean = np.eye(d)
    scale = 1e-6
    for _ in range(6):
        w = rng.normal(size=(d, d))/np.sqrt(d)
        score += s.evidence(design, design@a+scale*w)
        z -= clean.T@w+w.T@clean
        gram += clean.T@clean
        estimate = s.estimate(score, q)
        clean = s.instrument(p, q, 4)
        design = s.instrument(estimate, q, 4)
    limit = z[:q, q:]/(s.DELTA*(gram[0, 0]+gram[-1, -1]))
    np.testing.assert_allclose(estimate[:q, q:]/scale, limit, atol=5e-7)
