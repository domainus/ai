import json
from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase3 import rubric as r, slot, transfer as t


def samples(n, seed):
    raw = np.random.default_rng(seed).integers(0, 7, (n, 2, 13, 42))
    raw[:, 0, 7:] = raw[:, 0, :1]
    raw[:, 1, 1:7] = raw[:, 1, :1]
    return raw


def test_response_program_sees_only_paid_scout_outcomes():
    raw = samples(6, 101)
    with pytest.raises(ValueError):
        r.features(raw)
    x = r.features(raw[..., :6])
    assert not x[:, :, 0].any() and not x[:, 0, 7:].any() and not x[:, 1, 1:7].any()
    for i, h, j in np.ndindex(6, 2, 13):
        menu = raw[i, h, :, :6]
        diffs = [sum(int(y > a)-int(y < a) for y in others)
                 for a, others in zip(menu[j], menu.T, strict=True)]
        base = [sum(int(y > a)-int(y < a) for y in others)
                for a, others in zip(menu[0], menu.T, strict=True)]
        z = dict(zip(r.FIELDS, x[i, h, j], strict=True))
        assert z["rank"] == sum(diffs)-sum(base)
        assert z["hits"] == z["new_hit"]-z["lost_hit"]
        assert z["hits"] == z["small_hits"]+z["large_hits"]
    assert np.array_equal(r.select([r.INITIAL], x)[0], (raw[..., :6] == 0).sum(-1).argmax(-1))


def test_growing_practice_prefix_and_independent_contest_sum():
    a = samples(36, 83).reshape(6, 6, 2, 13, 42)
    history = r.evolve(234, a)
    earlier = r.evolve(234, a[:3])
    for name, path in history.items():
        assert path[:3] == earlier[name]
        old = r.INITIAL
        for g, row in enumerate(path, 1):
            offers = r.vary(234, old, g, name == "edit")
            if name == "edit":
                assert max((np.array(offers) != old).sum(-1)) <= 3
            x = r.features(a[:g, ..., :6])
            jury = (a[:g, ..., 6:] == 0).sum(-1)
            actual = []
            for w in offers:
                selected = (x @ w).argmax(-1)
                actual.append(sum(jury[k+(selected[k],)] for k in np.ndindex(g, 6, 2)))
            assert row["hits"] == actual and row["pick"] == actual.index(max(actual))
            assert row["rule"] == offers[row["pick"]]
            old = row["rule"]


def test_no_information_with_the_other_slots_feedback():
    raw = samples(18, 96)
    x = r.features(raw[..., :6])
    bank = r.vary(78, r.INITIAL, 1, False)
    choices = r.select(bank, x)
    assert np.array_equal(choices[..., ::-1], r.select(bank, x[:, ::-1]))
    assert (choices[..., 0] <= 6).all()
    assert ((choices[..., 1] == 0) | (choices[..., 1] >= 7)).all()
    assert not r.select(bank, 0*x).any()
    order = np.r_[0, 2, 4, 6, 1, 3, 5, 8, 10, 12, 7, 9, 11]
    assert np.array_equal(x[..., order, :], r.features(raw[..., order, :6]))


def test_code_control_has_no_current_task_executions():
    x = np.array([[[0, 0], [3, 4]], [[0, 0], [-3, 4]]])
    test = np.array([[[0, 0], [-3, 4], [3, 4]], [[0, 0], [-2, 0], [-3, 0]]])
    assert slot.fit(x, np.array([[0, 7], [0, -7]]), test, 1).tolist() == [2, 0]


@pytest.mark.parametrize("key", [5701])
def test_public_trial(key):
    p = t.e.HERE/f"transfer-{key}.json"
    record = json.loads(p.read_bytes())
    result = t.recount(record)
    a = np.array(record["hits"])
    assert a.shape == (18, 2, 13, 36) and a.min() >= 0 and a.max() <= 16
    assert result["starts"] == 18*2*36*16
    for name, row in result["scores"].items():
        counts = [int(y) for i, pair in enumerate(record["choices"][name])
                  for h, j in enumerate(pair) for y in a[i, h, j]]
        assert sum(counts) == row["hits"] <= result["separate"]
        assert row["swapped"] == result["scores"]["base"]["hits"]
        for k, rates in row["passes"].items():
            n = comb(16, int(k))
            rate = sum(n-comb(16-y, int(k)) for y in counts)/(n*len(counts))
            assert rates["mean"] == pytest.approx(rate, abs=1e-12)
    assert record["tokens"] == t.e.tokens(54, 0)
    stage = slot.stage(record)
    assert stage["hits"] <= result["separate"]
    assert np.all(np.isfinite(slot.shuffled(record)))
    for role, n, b in (("practice", 36, 42), ("reset", 18, 6), ("monitor", 18, 576)):
        logs = [v for v in record["costs"] if v["role"] == role]
        assert len(logs) == n and all(row["logical"] == 26 and row["starts"] == b for row in logs)
