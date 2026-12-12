import numpy as np
import pytest

from research.llm_rsi.phase2 import design as d
from research.llm_rsi.phase2 import loop, public
from research.llm_rsi.phase2.produce import teaching
from research.llm_rsi.phase2.runtime import rng
from research.llm_rsi.phase2.syntax import check_programs


def test_equal_realized_pressure_and_work():
    assert [d.exploration("early", g) for g in range(1, 6)] == [d.exploration("late", g) for g in range(5, 0, -1)]
    assert sum(d.WIDTH*d.exploration("early", g) for g in range(1, 6)) == 15360
    for arm in d.ARMS:
        w = d.work(arm)
        for g in range(6):
            for k in d.WIDTHS:
                base = (w["policy_forward"]+w["panel_forward"])*d.HOLDOUT*k
                assert g*w["training_flops"]+base == d.search_width(g, k)*base


def test_no_truth_to_ordinary_selectors():
    n = d.GROUPS*d.WIDTH
    logits = np.zeros((n, 3, 4))
    logits[1::d.WIDTH, :2, 0] = 10
    logits[4::d.WIDTH, :, 0] = 20
    truth = np.arange(n) % d.WIDTH == 6
    c = np.zeros(n, np.int8)
    assert (loop.choose("early", logits, c) == 1).all()
    assert (loop.choose("late", logits, c+1) == 4).all()
    assert (loop.choose("rank", logits, c) == 4).all()
    assert (loop.choose("perfect", logits, c, truth) == 6).all()
    assert (loop.choose("early", logits*0, c) == -1).all()
    with pytest.raises(ValueError):
        loop.choose("early", logits, c, truth)


def test_replay_provenance_and_limited_labels():
    q, (x, z) = teaching(12401, 2)
    short = (x[:d.ANCHORS], z[:d.ANCHORS])
    assert not public.development(q).any() and not public.development(x).any()
    past = [public.problems(rng("old", g), d.ANCHORS, role="anchor") for g in (1, 2)]
    assert public.partition(q, "query").all() and public.partition(x, "anchor").all()
    replay = None
    for arm in d.ARMS:
        winners = None if arm in d.SFT else (x[:7], z[:7], np.arange(7))
        data = loop.curriculum(arm, 12401, 3, (x, z) if arm == "sft" else short, past, winners)
        check_programs(data["tasks"], data["z"])
        src = data["source"]
        assert (public.grade(data["tasks"], data["z"]) == public.EXACT).all()
        assert (src < 0).sum() == (0 if arm in d.SFT or arm == "recent" else 256)
        if arm in d.RECURSIVE:
            assert np.array_equal(np.sort(data["index"][src > 0]), 3*d.ANCHORS+np.arange(7))
            if arm != "recent":
                old = np.sort(data["index"][src < 0])
                assert len(np.unique(old)) == 256
                if replay is None:
                    replay = old
                np.testing.assert_array_equal(old, replay)
            for i in (1, 2):
                assert set(public.key(data["tasks"][src == -i])) <= set(public.key(past[i-1][0]))
    with pytest.raises(ValueError):
        loop.curriculum("early", 12401, 3, (x, z), past)
    for n in (0, 1, 768):
        data = loop.curriculum("early", 12401, 1, short, [], (x[:n], z[:n], np.arange(n)))
        assert (data["source"] == 1).sum() == n
        assert (data["source"] == 0).sum() == d.EXAMPLES-n


def test_conditional_training_partition_and_optimizer_budget():
    x, _ = public.problems(rng("split"), 1024, tuple(range(3, 9)))
    masks = [public.partition(x, role) for role in public.ROLES]
    assert all(mask.any() for mask in masks)
    assert (np.stack(masks).sum(0) == 1).all()
    other = x.copy()
    other[:, [1, 2]] = x[:, [2, 1]]
    np.testing.assert_array_equal(public.bucket(x), public.bucket(other))
    for arm in d.ARMS:
        budget = d.work(arm)
        assert budget["steps"] == 16
        assert budget["steps"]*budget["batch"] == budget["targets"]
    for k in d.WIDTHS:
        assert 2*k*d.search_width(5, k) <= d.POOL


def test_role_immutable_across_sources():
    sets = []
    for role in public.ROLES:
        x, _ = public.problems(rng("roles"), 1280, tuple(range(3, 9)), role=role)
        assert public.partition(x, role).all()
        assert not public.development(x).any()
        keys = set(public.key(x))
        assert not any(keys & others for others in sets)
        sets.append(keys)
    with pytest.raises(ValueError):
        public.problems(rng("bad"), 32, role="query", dev=True)


def test_identical_replay_slots_even_when_approval_changes():
    x, z = public.problems(rng("paired"), d.ANCHORS, role="anchor")
    past = [public.problems(rng("earlier", g), d.ANCHORS, role="anchor") for g in (1, 2)]
    base = loop.curriculum("early", 2901, 3, (x, z), past, (x[:0], z[:0], np.arange(0)))
    slots = base["source"] < 0
    for n in (1, 255, 768):
        other = loop.curriculum("late", 2901, 3, (x, z), past, (x[:n], z[:n], np.arange(n)))
        np.testing.assert_array_equal(slots, other["source"] < 0)
        for key in ("index", "tasks", "z", "rotation", "source"):
            np.testing.assert_array_equal(base[key][slots], other[key][slots])
        recent = loop.curriculum("recent", 2901, 3, (x, z), past, (x[:n], z[:n], np.arange(n)))
        for key in ("index", "tasks", "z", "rotation", "source"):
            np.testing.assert_array_equal(other[key][~slots], recent[key][~slots])
        assert (recent["source"][slots] == 0).all()
