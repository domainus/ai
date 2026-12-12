import numpy as np
import pytest

from research.llm_rsi.phase2 import design as d
from research.llm_rsi.phase2 import loop, public
from research.llm_rsi.phase2.rehearsal import teaching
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
    history = [public.problems(rng("old", g), g*7) for g in (1, 2, 3)]
    for arm in d.ARMS:
        data = loop.curriculum(arm, 12401, 3, (x, z) if arm == "sft" else short, history)
        check_programs(data["tasks"], data["z"])
        src = data["source"]
        assert (public.grade(data["tasks"], data["z"]) == public.EXACT).all()
        assert ((src > 0) & (src < 3)).sum() == (0 if arm in d.SFT or arm == "recent" else 256)
        if arm in d.RECURSIVE:
            for i in range(1, 4):
                assert set(public.key(data["tasks"][src == i])) <= set(public.key(history[i-1][0]))
    with pytest.raises(ValueError):
        loop.curriculum("early", 12401, 3, (x, z), history)
    empty = [(x[:0], z[:0])]
    assert (loop.curriculum("early", 12401, 1, short, empty)["source"] == 0).all()
