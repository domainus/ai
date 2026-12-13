from itertools import product
from math import sqrt, pi, prod

import numpy as np

from research.llm_rsi.phase3 import conventions as cv


def test_recode_probability_by_fault_subsets():
    # Enumerate flips for one three-link probe plus its independent source error.
    for a in (0, .125, .5, .625, 1):
        means = [a]*3+[(1+cv.PRACTICE)/2]
        p = sum(prod(q if z else 1-q for z,q in zip(bits, means, strict=True))
                for bits in product([0, 1], repeat=4) if sum(bits) % 2 == 0)
        signs = list(product([-1, 1], repeat=5))
        h = cv.diagnose(np.asarray(signs))
        acc = sum(prod(p if x == 1 else 1-p for x in item)
                  for val,item in zip(h, signs, strict=True) if val == 1)
        actual = cv.theory(2*a-1, 3)
        np.testing.assert_allclose([actual["vote"], actual["correct"]], [p, acc], atol=1e-12)
        assert abs(actual["mean"] - (2*acc-1)*cv.ADVICE*sqrt(2/pi)) < 1e-12


def test_symmetric_conventions_and_one_fresh_lesson():
    study = cv.school(1410, 11)
    rng = np.random.default_rng(354)
    flip = rng.choice([1,-1], size=study.conventions.shape)
    estimate = cv.diagnose(study.replies)
    np.testing.assert_array_equal(cv.diagnose(study.replies*flip[..., None]), estimate*flip)
    np.testing.assert_array_equal(cv.train(study.lessons*flip[..., None], estimate*flip),
                                  cv.train(study.lessons, estimate))
    np.testing.assert_allclose(cv.train(study.lessons, estimate),
                                np.stack([p@x/len(p) for p,x in zip(estimate, study.lessons, strict=True)]))
    with np.testing.assert_raises(ValueError):
        cv.diagnose(study.replies[..., :-1])


def test_raw_moments_and_unrelated_practice():
    # Independent intervention changing calibration alone.
    s = cv.school(6411, 4096)
    w = cv.diagnose(s.replies)
    ob = cv.statistics(s, w)
    expected = cv.theory(1, 7)
    wrong = cv.statistics(s, np.roll(w, 1, 0))
    for name in ("correct", "mean", "orthogonal", "variance"):
        assert abs(ob[name]-expected[name]) < .008
        assert abs(wrong[name]-cv.theory(0, 7)[name]) < .008
