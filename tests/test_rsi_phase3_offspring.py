from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json

import numpy as np
import pytest

from research.llm_rsi.phase3 import offspring as trial
from research.llm_rsi.phase3 import patches as p
from research.llm_rsi.phase3.editor import START
from research.llm_rsi.phase3.recount_offspring import recount

DONOR = ("+1S", "-2D", "+3C", "+1K", "-2F", "+3B",
         "-4TG", "-2AA", "-5GA", "+4DS", "+1BH", "+4OA")


def test_crossover_must_copy_source_and_can_reverse_its_preference():
    cross = p.Cross(START, [DONOR]*3, 32, (1, 1, 1))
    protect = ("+1A", "+3G")
    reverse = protect+("-2A", "-8G")
    assert all(child[7:9] == START[7:9] for child in cross.children(protect))
    assert all(child[8] == DONOR[8] for child in cross.children(reverse))
    assert list(cross.children(None)) == [DONOR]*3
    assert list(cross.children(())) == list(cross.children(("+3A", "-3A")))
    for child in cross.children(protect):
        assert all(child[i] in (START[i], DONOR[i]) for i in range(12))
    with pytest.raises(ValueError):
        list(cross.children(("bad",)))


def test_compact_grammar_and_inheritance():
    assert p.unpack("".join(DONOR)+"|", True) == DONOR
    assert p.unpack("+2A-3U|", False) == ("+2A", "-3U")
    assert len(p.CUES) == len(set(p.CUES))
    with pytest.raises(ValueError):
        p.unpack("+2A-3U", False)
    source = DONOR[:6]+("-1AA",)*6
    for i, parent in enumerate(p.parents([source]*6, 131)):
        assert parent[:6] == DONOR[:6]
        assert sum(a == b for a, b in zip(parent[6:], START[6:])) == i % 3*3


def test_shared_trials_keep_parent_on_ties_and_check_scores():
    with ThreadPoolExecutor(2) as pool:
        b = trial.Bench(trial.Builder(), pool)
        graphs = [replace(trial.public_graph(seed, 12), key=seed+3) for seed in range(3)]
        slates = [[[START]*4, [START, DONOR, DONOR, START]]]
        winners, scores = trial.promote(b, slates, graphs)
    assert b.cost[0]["runs"] == 2 and b.cost[0]["logical"] == 8
    assert winners[0][0] == START
    assert scores[0][0][0] == scores[0][1][3]
    assert winners[0][1] == (DONOR if scores[0][1][1] > scores[0][1][0] else START)
    assert trial.panel(123, "monitor", 1) != trial.panel(123, "scout", 1)


def test_gate_fails_when_the_first_editor_explains_the_gain():
    history = [dict(g=g, pick=[g in (1, 4)]) for g in range(1, 7)]
    batch = [dict(deployed=[["p", "e"]+["same"]*6+["s", "f"]]*6)]*2
    cells = [[[1]*36, [1]*36]+[[8]*36]*6+[[1]*36]*2]*6
    result = trial.summarize(batch, [cells]*2, history)
    assert result["changed"] == [1, 4]
    assert result["metrics"]["E6"]["passes"]["1"]["mean"] == .5
    assert result["checks"]["uniform1"]
    assert not result["checks"]["changes"] and not result["checks"]["first1"]
    assert not result["passed"]


def test_one_parent_explained_each_later_practice_win():
    row = json.loads((trial.HERE/"offspring-5401.json").read_bytes())
    assert not recount(row)
    for h in row["history"][1:]:
        hits = np.array(h["hits"])
        diff = hits[:, h["pick"][0]]-hits[:, 0]
        assert np.count_nonzero(diff) == 1 and diff.sum() > 0 and not diff[2::3].any()
    for t, b in enumerate(row["batches"]):
        key = trial.seed(row["seed"], "reset", t)
        donors = [p.unpack(r, True) for r in b["trace"]["donor"]["raw"]]
        programs = [row["history"][0]["live"]+["-3A"], row["history"][1]["live"]]
        trials = trial.candidates([r[0] for r in b["deployed"]], donors, programs, key)
        assert all(a == b for a, b in trials)
    values = np.array([r for b in row["batches"] for r in b["scout"]])
    assert values[:, 1:3, 1:, 0].sum(0).tolist() == [[79, 48, 23], [8, 29, 23]]
