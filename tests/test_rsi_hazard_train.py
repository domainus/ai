"""Public fixtures only. No registered seed, ladder or training evidence."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from research.llm_rsi.exam import opening
from research.llm_rsi.metrics import numerators
from research.llm_rsi.policy import BUDGET, F, S, rng, deterministic
from research.llm_rsi.records import digest, encode, load, write
from research.llm_rsi.exploration import comparison
from research.llm_rsi.hazard import audit, design, evaluate, exam, model, prepare, report, task, train


def test_balancing_and_anchor_budget():
    assert np.array_equal(task.TABLE, audit.TABLE)
    for g in range(1, 6):
        ops, lengths, starts, designated = task.challenges(rng("c6-demo", g), g)
        ids = ops[:, 0]*8+starts
        n = np.bincount(ids)[24:]
        assert len(n) == 8*g and n.min() > 0 and n.sum() == 900
        assert (lengths == 5).all() and ((ops[:, 1:5] < 3)).all()
        assert np.bincount(starts[designated]).tolist() == [60]*8
        if g == 1:
            assert sorted(n) == [112]*4+[113]*4
        else:
            assert n[-8:].tolist() == [60]*8 and np.ptp(n[:-8]) <= 1
        left = task.labelled(rng("anchors"), 270-2*g, paired_pool=270)
        right = task.labelled(rng("anchors"), 270)
        assert all(np.array_equal(a, b[:-2*g]) for a, b in zip(left, right, strict=True))
        assert not left[3][:, 5:].any()
        assert 7200*F+(4*(1170-2*g)+8*g)*S == BUDGET == 14560*3*S


@deterministic
def test_seed_controls_histograms_and_reload(tmp_path, monkeypatch):
    train.train_seed(tmp_path, 996, generations=1)
    root = tmp_path/"996"
    monkeypatch.setattr(audit, "SEEDS", (996,))
    monkeypatch.setattr(audit, "K", 1)
    audit.run(tmp_path)
    before = model.restore(root/"initial.npz")
    first = (root/"pulse/model_1.npz").read_bytes()
    for arm in ("always", "flat", "frozen"):
        assert first == (root/arm/"model_1.npz").read_bytes()
    for arm in design.ARMS:
        path = root/arm/"model_1.npz"
        row = load(root/arm/"train_1.json")
        prepare.validate_work(row, 450)
        span, odds = prepare.numeric_screen(path, int(arm in design.PROJECTED))
        assert span < 55 and odds < 30
        if arm not in design.PROJECTED:
            assert not model.restore(path).offset.any()
            continue
        file = root/arm/"examples_1.npz"
        after = model.restore(path)
        seen = audit.projection(before, after, file, arm, 1)
        assert seen["error"] < 1e-5 and len(seen["first"]) == 8
        with np.load(file) as data:
            h = data["hist"]
            if arm == "raw":
                assert not np.array_equal(h[:, :8], h[:, 8:])
            else:
                assert np.array_equal(h[:, :8], h[:, 8:])
            x = torch.arange(24, 32)[:, None]
            base = before(x)[:, 0, :16].double().softmax(-1).detach().numpy()
            pred = (.1*data["batch"][:, None]*base+h)/(.1*data["batch"]+h.sum(-1))[:, None]
            current = after(x)[:, 0, :16].double().softmax(-1).detach().numpy()
            assert np.max(np.abs(current-pred)) < 1e-5
    row = load(root/"gradient/train_1.json")
    invalid = deepcopy(row)
    invalid["selected"]["tn"] = -1
    with pytest.raises(ValueError, match="confusion counts"):
        prepare.validate_work(invalid, 450)
    with pytest.raises(ValueError, match="offset"):
        prepare.numeric_screen(root/"pulse/model_1.npz")
    with np.load(root/"pulse/examples_1.npz") as data:
        fake = dict(data)
    stats = load(root/"pulse/train_1.json")
    projected = model.restore(root/"pulse/model_1.npz")
    fake["calibration_inputs"][0, -1] ^= 1
    with pytest.raises(ValueError, match="calibration rows"):
        audit.decisions(fake, stats)
    fake["calibration_inputs"][0, -1] ^= 1
    for name, reason in (("unbiased_logits", "unbiased logits"), ("target", "recorded optimum"),
                         ("prior", "recorded prior"), ("fitted", "fitted residual"),
                         ("tokens", "teacher replay tokens")):
        broken = {**fake, name: fake[name].copy()}
        broken[name].flat[-1] += 1
        with pytest.raises(ValueError, match=reason):
            audit.replay(broken, stats, before, before, projected)
    fake["hist"][0, 1] += 1
    with pytest.raises(ValueError, match="histogram replay"):
        audit.decisions(fake, load(root/"pulse/train_1.json"))
    # Use ordinary public length-five prompts to smoke-test every deployment rule.
    ops, lengths, *_ = task.challenges(rng("fixture"), 1)
    out, log = tmp_path/"score", tmp_path/"log"
    out.mkdir()
    with opening(log, "public test"):
        evaluate.score_seed(tmp_path, out, log, "toy", 996, ops[:6], lengths[:6], generations=1)
    rows = load(out/"996"/"rows.json")
    assert sum("projection" in row for row in rows) == len(design.PROJECTED)
    assert len(rows) == 1+5*len(design.SEARCH)+len(design.ARMS)
    assert all(r["projection"]["error"] < 1e-5 for r in rows if "projection" in r)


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
    prepare.producer.worker(tmp_path/"out", 996, probe=True)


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
        stress[str(n)] = dict(groups=size, tp=size//4, fn=0, predicted_accuracy=.25,
                              strata=bins, bounded=True, predicted_gap=.01, gap=.02, accuracy=.25)
    rules = ("rank", "cap", "short5", "copy25", "perfect", "fallback")
    base = {"arm": "initial", "g": 0, "deployment_flops": BUDGET, "rungs": rungs, "ranks": ranks,
            "early_calls": 99, "stress": {r: stress for r in rules}, "proposal": {r: {"gap": 0} for r in rules}}
    cells = [base] + [{**base, "g": g, "arm": arm, "deployment_flops": (g+1)*BUDGET,
                       "stress": stress, "training": {"selected_valid": 30, "learned": 31, "selected": {"acceptance": .5}}}
                      for arm in design.ARMS+design.SEARCH for g in range(1, design.K+1)]
    for cell in cells:
        arm = cell["arm"]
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
    assert result["projection"]["pass"] and result["projection"]["arms"]["pulse"]["rows"] == 1920
    gate = {(s, r["arm"], r["g"]): deepcopy(r) for s in design.SEEDS for r in cells}
    row = gate[design.SEEDS[2], "pulse", 1]["projection"]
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
    assert result["sampling"]["checks"] == 5184
    assert len(result["guards"]["checks"]) == 96
    assert result["guards"]["checks"][0]["sample_gaps"] == [.02, .02]
    cells[1]["grade_draws"] = 0
    (tmp_path/str(design.SEEDS[0])/"rows.json").write_bytes(encode(cells))
    with pytest.raises(ValueError, match="verifier cost"):
        report.analyze(tmp_path)


def test_screen_checks_common_logit_and_nonfinite_tensors(tmp_path):
    net = model.new_model(999)
    with torch.no_grad():
        net.embedding.weight[:16] = 40.
        net.norm.weight.fill_(1.)
    train.checkpoint(net, tmp_path/"common.npz")
    with pytest.raises(ValueError, match="absolute logit"):
        prepare.numeric_screen(tmp_path/"common.npz")
    tensors = {name: value.numpy().copy() for name, value in net.state_dict().items()}
    for i, problem in enumerate((np.inf, np.nan, 1e6)):
        tensors["embedding.weight"][40, 0] = problem
        broken = tmp_path/f"fault{i}.npz"
        np.savez(broken, **tensors)
        with pytest.raises(ValueError, match="checkpoint magnitude"):
            prepare.numeric_screen(broken)
