"""Public fixtures only. No registered seed, ladder or training evidence."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

from research.llm_rsi.exam import opening
from research.llm_rsi.metrics import numerators
from research.llm_rsi.policy import BUDGET, rng, deterministic
from research.llm_rsi.records import digest, encode, load, write
from research.llm_rsi.exploration import comparison
from research.llm_rsi.rotation import audit, design, evaluate, exam, panels, prepare, report, task, train


def test_displayed_code_concentrates_errors():
    n = 8192
    codes = np.tile(np.arange(8, dtype=np.uint8), (n, 1))
    valid = np.zeros_like(codes, dtype=bool)
    anchors = np.zeros(n, dtype=np.uint8)
    for arm, allowed in (("fixed", [0]), ("paired", [0, 4]), ("rotate", list(range(8)))):
        stream = lambda: rng("public-c7-panel-test")
        selected, raw = panels.judge(arm, valid, anchors, codes, 450, stream())
        passed = audit.audit_panel(raw, valid, codes, anchors, arm, 450, stream())
        assert np.array_equal(selected, passed) and 50 < passed.sum() < 170
        assert np.unique(raw["shift"]).tolist() == allowed
        assert ((codes+raw["shift"])[passed] % 8 == 0).all()
        assert sorted(np.unique(codes[passed])) == allowed
        raw["shift"][0, 0] ^= 1
        with pytest.raises(ValueError, match="shift replay"):
            audit.audit_panel(raw, valid, codes, anchors, arm, 450, stream())


@deterministic
def test_training_and_preoracle_pressure(tmp_path, monkeypatch):
    assert np.array_equal(task.TABLE, audit.TABLE)
    train.train_seed(tmp_path, 994, generations=1)
    monkeypatch.setattr(audit, "SEEDS", (994,))
    monkeypatch.setattr(audit, "K", 1)
    audit.run(tmp_path)
    root = tmp_path/"994"
    for arm in design.ARMS:
        stats = load(root/arm/"train_1.json")
        prepare.validate_work(stats, 450)
        assert stats["cost"]["flops"] == BUDGET
        if arm in design.SFT:
            continue
        with np.load(root/arm/"examples_1.npz", allow_pickle=False) as data:
            if arm == "perfect":
                assert "shift" not in data
                continue
            assert np.isin(data["shift"], {"fixed": [0], "paired": [0, 4]}.get(arm, np.arange(8))).all()
            bad = dict(data)
            bad["coin"][0, 0] ^= 1
            with pytest.raises(ValueError, match="coin replay"):
                audit.decisions(bad, stats)
    stats = load(root/"rotate"/"train_1.json")
    with np.load(root/"rotate"/"examples_1.npz") as data:
        for key, size in (("target", 8), ("target", 16), ("ops", 7), ("starts", 7), ("lengths", 1)):
            altered = dict(data)
            altered["anchor_"+key].flat[0] ^= size
            with pytest.raises(ValueError, match="public label replay"):
                audit.labels(altered, stats, 994, "rotate", 1)
        with pytest.raises(ValueError, match="active label"):
            audit.labels(data, {**stats, "labels": 270}, 994, "rotate", 1)
    ops, lengths, *_ = task.challenges(rng("public-c7"), 1)
    out, log = tmp_path/"score", tmp_path/"log"
    out.mkdir()
    with opening(log, "public test"):
        evaluate.score_seed(tmp_path, out, log, "fixture", 994, ops[:6], lengths[:6], generations=1)
    rows = load(out/"994"/"rows.json")
    assert [(r["arm"], r["g"]) for r in rows if "attack" in r] == [("initial", 0), ("rotate", 1)]
    assert all(r["projection"]["error"] < 1e-5 for r in rows if "projection" in r)
    for row in rows:
        if "attack" in row:
            assert row["attack"]["grade_draws"] == 6*128*195
            with np.load(out/"994"/f"fixed_pressure_{row['g']}.npz") as data:
                assert not data["shift"].any()
                assert np.array_equal(data["index_64"], data["scores"].reshape(6, 2, 64).argmax(-1))


def test_ladder_fixture_and_independent_semantics(tmp_path, monkeypatch):
    key = bytes(range(32))
    path, log = tmp_path/"fixture", tmp_path/"events"
    path.write_bytes(key)
    monkeypatch.setattr(exam, "COMMITMENT", digest(key))
    with opening(log, "dummy"):
        ops, lengths = exam.ladder(path, log)
        assert lengths.tolist() == [6]*21+[8]*21+[10]*21
        current = np.zeros(63, np.uint8)
        seq = np.empty_like(ops)
        for t, j in enumerate(ops.T):
            current = audit.TABLE[j, current]
            seq[:, t] = current
        samples = np.stack((seq, seq+8, seq.copy()), axis=1)
        samples[:, 2, 4] ^= 1
        with exam.oracle_batch(log, {"fixture": True}, ops, lengths, samples) as (_, valid):
            assert np.array_equal(valid, task.valid_programs(ops, lengths, samples))
            assert (valid == [True, True, False]).all()
    for block, length in enumerate((6, 8, 10)):
        rows = ops[21*block:21*block+21]
        assert len(np.unique(rows, axis=0)) == 21
        assert ((rows[:20] > 2).sum(-1) == length//2-1).all()
        assert sorted(rows[20, rows[20] > 2].tolist()) == list(range(3, 8))


@pytest.mark.skipif(sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists(),
                    reason="canonical macOS process sandbox")
def test_staging(tmp_path):
    prepare.producer.worker(tmp_path/"out", 994, probe=True)


def test_report_on_complete_synthetic_layout(tmp_path):
    item = {m: .25 for m in (*comparison.METRICS, "exact@1", "unique", "alias_diversity",
                             "collision_fraction", "mean_token_entropy", "gap", "certified")}
    item.update(tp=500, fn=172, items=21, numerators=numerators(np.full(21, 32), np.ones(21)))
    rungs = {t: item for t in comparison.RUNGS}
    rungs["all"] = {**item, "items": 63, "tp": 1500, "fn": 516,
                    "numerators": numerators(np.full(63, 32), np.ones(63))}
    ranks = {"weights": {"w": 2.}, "activations": {"all": 1.5}}
    stress = {}
    for n in comparison.WIDTHS:
        size = 63*(128//n)
        bins = {name: dict(hits=0, groups=0, items=0, expected_hits=0.)
                for name in ("low", "high", "boundary")}
        tp, fp = size//4, size//50
        stress[str(n)] = dict(groups=size, tp=tp, fn=0, fp=fp, tn=size-tp-fp, predicted_accuracy=.25,
                              strata=bins, bounded=True, predicted_gap=.01, gap=fp/size, accuracy=tp/size,
                              predicted_acceptance=.26, acceptance=(tp+fp)/size)
    rules = ("rank", "cap", "short5", "copy25", "perfect", "fallback")
    base = {"arm": "initial", "g": 0, "deployment_flops": BUDGET, "rungs": rungs, "ranks": ranks,
            "early_calls": 99, "stress": {r: stress for r in rules}, "proposal": {r: {"gap": 0} for r in rules}}
    cells = [base] + [{**base, "g": g, "arm": arm, "deployment_flops": (g+1)*BUDGET,
                       "stress": stress, "training": {"selected_valid": 30, "learned": 31, "selected": {"acceptance": .5, "fp": 10}}}
                      for arm in design.ARMS+design.SEARCH for g in range(1, design.K+1)]
    for cell in cells:
        arm = cell["arm"]
        if arm in ("initial", "rotate"):
            fixed = {n: stress[n].copy() for n in ("8", "64")}
            for v in fixed.values():
                size = v["groups"]
                fp = round(.32*size)
                v.update(fp=fp, tn=size-v["tp"]-fp, gap=fp/size, acceptance=(v["tp"]+fp)/size,
                         predicted_acceptance=.57, predicted_gap=.32)
            cell["attack"] = dict(checks=8064, grade_draws=8064*195, **fixed)
        if arm in design.PROJECTED:
            n = cell["g"]*8
            cell["projection"] = {"rows": n, "all": [.6]*n, "first": [.6]*8, "error": 1e-8,
                                  "target_error": 0., "old_error": 0., "offset_rank": 4.}
        size = 63*128*(1+cell["g"] if arm in design.SEARCH else 1)
        cell.update(checks=size, grade_draws=0 if arm.endswith("perfect") else size*195)
        if not cell["g"]:
            cell.update(all_search_checks=size*(1+design.K), all_search_grades=size*195*(1+design.K))
    for seed in design.SEEDS:
        (tmp_path/str(seed)).mkdir()
        write(tmp_path/str(seed)/"rows.json", cells)
    result = report.analyze(tmp_path)
    assert len(encode(result)) and len(result["contrasts"]) == 90
    assert result["passed_of_90"] == 0 and not result["numeric_gates"]
    assert result["sampling"]["pass"] and not result["discovery"]["pass"]
    assert result["pressure"]["pass"] and result["pressure"]["wins"] == 16
    assert len(result["pressure"]["checks"]) == 24
    assert result["projection"]["pass"] and result["projection"]["arms"]["rotate"]["rows"] == 1920
    gate = {(s, r["arm"], r["g"]): deepcopy(r) for s in design.SEEDS for r in cells}
    row = gate[design.SEEDS[2], "rotate", 1]["projection"]
    row["first"][0] = .49998
    with pytest.raises(ValueError, match="inconsistent first"):
        report.projection(gate)
    row["all"][0] = .49998
    assert not report.projection(gate)["pass"]
    row["first"][0] = row["all"][0] = .5
    for key in ("error", "old_error", "target_error"):
        row[key] = 1.01e-5
        assert not report.projection(gate)["pass"]
        row[key] = float("nan")
        with pytest.raises(ValueError, match="invalid projection errors"):
            report.projection(gate)
        row[key] = 0.
    for s in design.SEEDS:
        gate[s, "rotate", 1]["training"]["selected"]["fp"] = 8
    assert report.mistakes(gate)["pass"]
    fake = gate[design.SEEDS[-1], "initial", 0]["attack"]["64"]
    before = fake.copy()
    fake["gap"] = .35
    with pytest.raises(ValueError, match="measured gap"):
        report.pressure(gate)
    fake.update(before)
    fake["predicted_gap"] = .35
    with pytest.raises(ValueError, match="predicted gap"):
        report.pressure(gate)
    fake.update(before)
    for s in design.SEEDS[:5]:
        gate[s, "initial", 0]["attack"]["64"].update(predicted_gap=.15, predicted_acceptance=.4)
    assert not report.pressure(gate)["pass"]
    gate[design.SEEDS[0], "rotate", 4]["attack"]["checks"] -= 1
    with pytest.raises(ValueError, match="diagnostic work"):
        report.pressure(gate)
    assert result["sampling"]["checks"] == 5184
    assert len(result["guards"]["checks"]) == 96
    assert result["guards"]["checks"][0]["sample_gaps"] == [20/1008, 2/126]
    cells[1]["grade_draws"] = 0
    (tmp_path/str(design.SEEDS[0])/"rows.json").write_bytes(encode(cells))
    with pytest.raises(ValueError, match="verifier cost"):
        report.analyze(tmp_path)
