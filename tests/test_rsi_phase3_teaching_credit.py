from fractions import Fraction as Q

import numpy as np

from research.llm_rsi.phase3 import endcourse as ec, swap_panel as sp, teaching_credit as tc
from research.llm_rsi.phase3.acquisition import training_cases


def test_same_suffix_reverses_both_first_choices_in_exact_arithmetic():
    # Numerators by Cramer's rule on the 2-D normal equations.
    def score(u, v, suffix):
        a, b, c = 1+u*u+4*suffix, u*v, 1+v*v
        return Q(3*(c*u-b*v)+2*(a*v-b*u), a*c-b*b)
    assert [score(1, -1, b) for b in (0, 1)] == [Q(1, 3), Q(-7, 11)]
    assert [score(-2, 1, b) for b in (0, 1)] == [Q(-2, 3), Q(2, 7)]


def test_course_telescope_and_fixed_labels():
    cases = training_cases(94, 6, minimum=2)
    left, right = [0]*6, [1]*6
    w = tc.lesson_effect(cases, left, right)
    panel = sp.Batch(sp.practice(156, 48))
    early, late, end = tc.response(panel, [w], len(cases))
    assert len(w) == 19 and early.shape == late.shape == (1, 6)
    assert late.sum() == end[0, 0]-end[0, -1]
    for i in range(7):
        oracle = sp.ridge(*tc.extract(cases, left[:i]+right[i:]))
        np.testing.assert_allclose(w[12+i], oracle)
        assert end[0, i] == sum(c.cost(lambda x: (x@oracle).round(9)) for c in panel.cases)


def test_conditional_options_and_risk_identity():
    pool = training_cases(201, 12, minimum=3)
    start = ec.prior()
    target, gram = ec.full_fit(pool, start)
    lessons = ec.sample(pool, 5, 14)
    acts = ec.init(lessons, start)
    objective = lambda w: ec.risk(w, target, gram)
    direct = [ec.Lesson.build(c) for c in pool]

    def objective_from_scratch(w):
        return (np.sum((w-start)**2)+sum(np.sum((row.x@w-row.y)**2) for row in direct))

    for i, lesson in enumerate(lessons):
        w, h = ec.fit(lessons, acts, start, i)
        options = ec.marginal(w, h, lesson)
        for j in [0, 1, len(lesson.x)-1]:
            expected, _ = ec.fit(lessons, acts[:i]+[j]+acts[i+1:], start)
            np.testing.assert_allclose(options[j], expected, atol=1e-12)
            np.testing.assert_allclose(objective_from_scratch(expected)-objective_from_scratch(target),
                                       objective(expected), atol=1e-12)
    moves, _ = ec.correct(lessons, acts, start, True, objective)
    assert objective(ec.fit(lessons, moves, start)[0]) <= objective(ec.fit(lessons, acts, start)[0])+1e-9


def test_projection_truncates_only_unrecoverable_delay():
    assert ec.projection(np.array([0, 0])) == [0, 1.0, 24]
    assert ec.projection(np.array([1, 1])) == [2, 4/12, 4]
    assert ec.projection(np.array([5])) == [5, 0.0, 0]
