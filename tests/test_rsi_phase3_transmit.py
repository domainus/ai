import json

import numpy as np

from research.llm_rsi.phase3 import autodidact as u, transmit as t


def test_replay_uses_recorded_order_in_sorted_json():
    record = json.loads((t.HERE/"transmit-7002.json").read_bytes())
    assert t.analyze(record["transfer"]) == record["report"]


def test_default_and_identifiable_contrasts():
    rng = np.random.default_rng(144)
    for n in (4, 10, 32):
        x = u.unit(rng.normal(size=(10, n)))
        m = t.separate(x)
        assert np.array_equal(x[0], m[0])
        assert np.allclose(m[0] @ m[1:].T, 0)
        assert np.linalg.norm(m, 2) <= 1+1e-12
        assert np.allclose(u.update(u.BASE, 0, m), u.update(u.BASE, 0, x))
        if n == 32:
            assert np.allclose(m @ m.T, np.eye(10))
    assert not t.separate(np.zeros((10, 32))).any()
    x = np.tile(u.BASE, (10, 1))
    assert not t.separate(x)[1:].any()


def test_singular_value_shrinkage():
    eps = .001
    x = np.array([[1., 0., 0.], [0., 1., 0.], [np.sqrt(1-eps**2), 0., eps]])
    assert np.allclose(t.separate(x), np.diag([1, 1, .02]))


def test_teacher_stage_does_not_move_the_default_actor():
    rng = np.random.default_rng(2026)
    def fixture():
        return [(rng.normal(size=(7, 32)), rng.integers(1, 54, size=(3, 4, 7))) for _ in range(6)]
    programs = u.trials(u.BASE, u.unit(rng.normal(size=(6, 10))))
    pairs = [(fixture(), fixture()) for _ in range(2)]
    params, trace = t.teach({"g0": u.BASE, "ls": u.RIDGE}, pairs, fixture(), programs, 4)
    assert np.allclose(trace["raw"][0], trace["spread"][0])
    assert np.allclose(params["raw"][0], params["teacher"][0])
    assert np.allclose(params["student"][0], params["both"][0])
