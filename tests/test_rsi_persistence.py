"""No primary or retired test data is used here."""

import json

import numpy as np
import pytest

from research.llm_rsi.design import DECISIONS, SEARCH
from research.llm_rsi.exam import opening
from research.llm_rsi.finite import evaluate as blind, report
from research.llm_rsi.finite.design import ARMS, K, SEEDS
from research.llm_rsi.finite.train import train_seed
from research.llm_rsi.metrics import numerators
from research.llm_rsi.policy import BUDGET, active, rng
from research.llm_rsi.public import prompts
from research.llm_rsi.records import digest, load


def test_second_ladder_split_on_fixture(tmp_path, monkeypatch):
    key = tmp_path / "test-only"
    key.write_bytes(bytes(range(32)))
    monkeypatch.setattr(blind, "COMMITMENT", digest(key.read_bytes()))
    log = tmp_path / "receipt"
    with opening(log, "fixture"):
        ops, lengths = blind.ladder(key, log)
    assert len(np.unique(ops, axis=0)) == 63
    assert np.array_equal(lengths, np.repeat([7, 9, 10], 21))
    assert not ops[np.arange(63), lengths - 1].any()
    assert ops[np.arange(63), lengths - 2].all()
    assert not ops[~active(lengths)].any()


def public_bank():
    bank = {}
    for s in SEEDS:
        for arm in ("initial", *ARMS, *SEARCH):
            for g in ([0] if arm == "initial" else range(1, K+1)):
                good = 4 * g + (10 if arm == "drift3" and g >= 3 else 0)
                numer = numerators(np.full(63, good), np.ones(63))
                bank[s, arm, g] = {"rungs": {"all": {"exact@1": good/128, "items": 63,
                                                       "numerators": numer}}}
    return bank


def test_local_vs_persistent_change_and_large_family():
    bank = public_bank()
    study = report.persistence(bank)
    assert study["pass"] and study["endpoint"]["wins"] == 16
    assert study["endpoint"]["p"] == 1 / 65536
    tests = report.contrasts(bank)
    assert len(tests) == 300
    assert all(row["holm"] >= row["p"] for row in tests)
    for s in SEEDS:
        bank[s, "drift3", K]["rungs"]["all"]["exact@1"] = .32
    assert not report.persistence(bank)["pass"]


def test_control_work_and_adaptive_state_with_independent_recheck(tmp_path):
    args = dict(arms=("drift2",), generations=2)
    train_seed(tmp_path, 883, **args)
    ops, lengths = prompts(rng("public-layout"), 5)
    log = tmp_path / "receipt"
    with opening(log, "public"):
        for replica in ("a", "b"):
            out = tmp_path / replica
            out.mkdir()
            blind.score_seed(tmp_path, out, log, replica, 883, ops, lengths, **args)
    assert load(tmp_path / "a/manifest_883.json") == load(tmp_path / "b/manifest_883.json")
    cells = load(tmp_path / "a/883/rows.json")
    assert len(cells) == 33
    per_draw = cells[0]["deployment_flops"]
    assert per_draw * 63 == BUDGET * 5
    assert cells[0]["all_search_work"]["flops"] == 11 * per_draw
    assert all(cell["deployment_flops"] == per_draw * (1 + cell["g"]) for cell in cells[1:31])
    assert cells[-1]["next_d"] == pytest.approx(3/8-cells[-1]["training"]["selected_valid"]/3600)
    access = [json.loads(line) for line in log.read_bytes().splitlines() if b'"score"' in line]
    assert [row["draws"] for row in access] == [11 * DECISIONS, DECISIONS, DECISIONS] * 2


def test_initial_calibration_and_channel_switch(monkeypatch):
    from research.llm_rsi.design import WIDTHS
    from research.llm_rsi.law import PERFECT, adaptive
    from fractions import Fraction

    bank = public_bank()
    for seed in SEEDS:
        grid = {}
        for n in WIDTHS:
            m = 63 * (128 // n)
            for rule in ("cap", "rank"):
                hits = round(m * (.50 if n == 1 else .4 if n >= 6 and rule == "rank" else .6))
                grid[f"{rule}_{n}"] = dict(groups=m, tp=hits, fn=0, fp=m-hits if n > 1 else 0,
                                          predicted_accuracy=hits/m, predicted_acceptance=1 if n > 1 else hits/m)
        bank[seed, "initial", 0]["stress"] = grid
        for arm in ARMS:
            for g in report.G:
                bank[seed, arm, g]["training"] = {"selected_valid": g*30}
    assert report.calibration(bank)["pass"]
    channels = []
    monkeypatch.setattr(report.shared, "load_p", lambda path, seed, name: np.ones(1))
    def predict(p, channel):
        channels.append(channel)
        return p
    monkeypatch.setattr(report.shared, "drift_signs", predict)
    result = report.transfer(None, bank)
    assert all(not x["pass"] for x in result.values())
    second = len(SEEDS) * K
    assert channels[second:second+3] == [adaptive(Fraction(1, 2)).capped(),
                                        adaptive(Fraction(1, 30)).capped(), adaptive(Fraction(2, 30))]
    assert channels[-second:] == [PERFECT] * second
