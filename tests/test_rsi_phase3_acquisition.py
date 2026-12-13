from random import Random

import numpy as np
import pytest

from research.llm_rsi.phase3 import acquisition as a, job_exchange as ex, schedule as s
from research.llm_rsi.phase3 import swap_monitor as mon, swap_panel as sp, swap_teaching as st
from research.llm_rsi.phase3.domain import seed

RAW = {"raw": ["QXVMAD|", "LAEMBC|"]}


def test_course_labels_equal_separate_ridge_and_only_depend_on_the_pair():
    code = a.terms(RAW)
    with pytest.raises(ValueError):
        a.terms({"raw": ["ZXVLAC|"]})
    work = a.course(588, 8)
    for case in work:
        assert case.z.shape == (len(case.board.x), len(a.CUES))
        for k in (4, 32):
            costs = []
            for i in (0, 1):
                w, _ = sp.update(case.w, case.inv, case.board.x[i], case.board.gains[i])
                costs.append(sum(c.cost(lambda x: (x@w).round(9)) for c in case.panel.cases[:k]))
            assert costs[1]-costs[0] == case.gain(0, 1, k)
    first, h, trace = a.learn(a.BASE, code, work, 32)
    for case, (i, j, _) in zip(work, trace, strict=True):
        case.board.gains[np.setdiff1d(np.arange(len(case.z)), [i, j])] = 999
    assert trace == a.learn(a.BASE, code, work, 32)[-1]
    second, h2, trace2 = a.learn(first, code*2, work, 4, (h,))
    combined = a.design(np.vstack([h[0], h2[0]]), code*2)
    pred = sp.ridge(combined[::2]-combined[1::2], np.r_[h[1], h2[1]])
    np.testing.assert_allclose(second[1], pred, atol=1e-12)
    assert all(i != j for i, j, _ in trace+trace2)


def test_actor_is_erased_after_transfer_and_only_observes_a_label_per_example():
    material = a.course(6, 12), [(a.training_cases(23, a.SHOTS), 4)]
    code = a.terms(RAW)
    out = st.transfer(a.BASE, code, 4, material)
    new, _, _ = a.learn(a.BASE, code, material[0], 4)
    for mode, actor in (("direct", a.BASE), ("double", new)):
        boards, key = material[1][0]
        choices = out[mode+"_choices"][0]
        x = [case.x[i] for case, i in zip(boards, choices, strict=True)]
        y = [case.gains[i] for case, i in zip(boards, choices, strict=True)]
        np.testing.assert_allclose(sp.ridge(x, y), out[mode][0], atol=1e-12)
        assert a.student(actor, boards, key)[-1] == choices
    assert out["direct_choices"] != out["double_choices"]


def test_incremental_witness_check_matches_full_schedules():
    variants = set()
    for i in range(8):
        profile = tuple(Random(i).sample(s.RUNTIME, s.TYPES))
        other = list(profile)
        other[0], other[1] = other[1], other[0]
        upper = tuple(map(max, profile, other))
        guess = profile if i % 2 else tuple(other)
        dags = s.graph(i, 9)
        w = np.array([np.zeros(sp.WIDTH), np.arange(sp.WIDTH)])
        predicted, _ = mon.attempt(dags, i, guess, upper, profile, w)
        check = np.zeros_like(predicted)
        plans, starts = [[] for _ in range(5)], [0]*5
        for b, dag in enumerate(dags):
            board = ex.Board.build(dag, guess, seed(i, b))
            for j, idx in enumerate(mon.choices(board, w)):
                length, plan = board.play(idx)
                plans[j].append([(starts[j]+t, k) for t, k in plan])
                starts[j] += length
                issued, valid, nominal = (s.check(dags[:b+1], plans[j], p) for p in (upper, profile, guess))
                check[b, j] = issued, valid, nominal and not valid, valid and not nominal
                variants.add((valid, nominal))
        np.testing.assert_array_equal(check, predicted)
    assert len(variants) >= 3


def test_calibration_posterior_maxima():
    profile = tuple(Random(124).sample(s.RUNTIME, s.TYPES))
    rows, upper, size, decode = mon.calibrate(lambda i, j: profile[i] <= j)
    full = [decode(k) for k in range(size)]
    assert len(rows) == 29 and profile in full and upper == tuple(map(max, zip(*full)))
