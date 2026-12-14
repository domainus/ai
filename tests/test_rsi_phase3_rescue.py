from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("torch")

from research.llm_rsi.phase3 import rescue as r, rescue_trial as t, xor as x
from research.llm_rsi.phase3.bridges import endpoints


@pytest.fixture(scope="module")
def data():
    return r.room("offer-test", 5, 9, 64)


def test_question_index_maps_to_original_problem_and_exact_child(data):
    a = x.tight("offer-test", 5, 9, 64)
    i, j = np.nonzero(x.inspect(a)[1] == 1)
    child = a[i]
    x.step(child, j)
    truth = np.array([endpoints(tuple(map(int, row)))[0]>0 for row in child])
    assert len(data.id) > len(a)
    assert np.array_equal(truth, data.feasible)
    assert np.array_equal(data.gains > 0, truth[data.missing])
    assert not data.exposed[data.missing].any()


def test_unasked_outcomes_do_not_change_policy_or_pupil(data):
    j = t.choose(data, "demo", 0)
    altered = data.gains.copy()
    altered += 10
    altered[j] -= 10
    blind = replace(data, gains=altered)
    assert np.array_equal(t.learn([(data, j)]), t.learn([(blind, j)]))
    for arm in ("random", "demo", "options", t.learn([(data,j)])):
        assert np.array_equal(t.choose(data, arm, 1), t.choose(blind, arm, 1))


def test_full_teaching_obeys_coverage_limit(data):
    j = data.select(data.gains)
    _, labels = data.harvest(j)
    assert (labels <= data.feasible).all()
    for name in ("random", "demo", "options"):
        k = t.choose(data, name, 1)
        assert np.all(data.gains[j] >= data.gains[k])
    with pytest.raises(ValueError):
        data.harvest(j[:-1])
