"""Public fixtures only. No registered seed, ladder or training evidence."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from research.llm_rsi.exam import opening
from research.llm_rsi.metrics import numerators, pass_table
from research.llm_rsi.policy import BUDGET, F, S, Meter, rng, deterministic
from research.llm_rsi.records import digest, encode, load, write
from research.llm_rsi.exploration import comparison
from research.llm_rsi.aliases import audit, design, evaluate, exam, model, prepare, report, sample, task, train


def test_balancing_and_anchor_budget():
    assert np.array_equal(task.TABLE, audit.TABLE)
    for g in range(1, 6):
        ops, lengths, starts = task.challenges(rng("c8-demo", g))
        ids = ops[:, 0]*8+starts
        assert sorted(np.bincount(ids)[24:]) == [22]*20+[23]*20
        assert (lengths == 5).all() and (ops[:, 1:] < 3).all()
        left = task.labelled(rng("anchors"), 260)
        right = task.labelled(rng("anchors"), 270)
        assert all(np.array_equal(a, b[:-10]) for a, b in zip(left, right, strict=True))
        assert not left[3][:, 5:].any()
        assert 7200*F+(4*1160+40)*S == BUDGET == 14560*3*S


@deterministic
@torch.no_grad()
def test_contextual_alias_sampling():
    net = model.new_model(980)
    net.calibrated = True
    net.surface[24:] = .95
    ops = np.tile(np.arange(10, dtype=np.uint8) % 8, (4, 1))
    starts = np.arange(4, dtype=np.uint8)
    def draw(tag):
        return sample.propose(net, ops, starts, 0., rng("semantic"), rng(tag), Meter())
    a, b = draw("alias1"), draw("alias2")
    assert np.array_equal(a["tokens"] % 8, b["tokens"] % 8)
    assert np.isfinite(a["entropy"]).all()
    x = np.repeat(ops, 8, axis=0).astype(np.int64)*8
    x[:, 0] += np.repeat(starts, 8)
    tokens = a["tokens"].reshape(-1, 10)
    x[:, 1:] += tokens[:, :-1] % 8
    for j in range(10):
        logp = net(torch.from_numpy(x[:, :j+1]))[:, -1, :16].log_softmax(-1)
        want = logp.numpy()[np.arange(len(tokens)), tokens[:, j]]
        np.testing.assert_allclose(want, a["logp"][:, :, j].ravel(), rtol=0, atol=1e-12)


@deterministic
def test_seed_controls_histograms_and_reload(tmp_path, monkeypatch):
    train.train_seed(tmp_path, 996, generations=1)
    root = tmp_path/"996"
    monkeypatch.setattr(audit, "SEEDS", (996,))
    monkeypatch.setattr(audit, "K", 1)
    audit.run(tmp_path)
    before = model.restore(root/"initial.npz")
    peer = None
    for arm in design.ARMS:
        path = root/arm/"model_1.npz"
        row = load(root/arm/"train_1.json")
        prepare.validate_work(row, 450)
        span, odds, digest, minimum = prepare.numeric_screen(path, arm in design.PROJECTED)
        assert span < 55 and odds < 30
        if arm not in design.PROJECTED:
            assert minimum is None and not model.restore(path).offset.any()
            continue
        if arm in design.MATCHED:
            peer = peer or digest
            assert peer == digest
        file = root/arm/"examples_1.npz"
        after = model.restore(path)
        seen = audit.projection(before, after, file, arm, 1)
        assert seen["error"] < 1e-5 and len(seen["H"]) == 40
        assert (seen["alias_change"] > 0) == (arm in ("raw", "half"))
        assert minimum > 0
    row = load(root/"gradient/train_1.json")
    invalid = deepcopy(row)
    invalid["selected"]["tn"] = -1
    with pytest.raises(ValueError, match="confusion counts"):
        prepare.validate_work(invalid, 450)
    with pytest.raises(ValueError, match="changed control"):
        prepare.numeric_screen(root/"keep/model_1.npz")
    with np.load(root/"keep/examples_1.npz") as data:
        fake = dict(data)
    stats = load(root/"keep/train_1.json")
    projected = model.restore(root/"keep/model_1.npz")
    fake["calibration_inputs"][0, -1] ^= 1
    with pytest.raises(ValueError, match="calibration rows"):
        audit.decisions(fake, stats)
    fake["calibration_inputs"][0, -1] ^= 1
    for name, reason in (("unbiased_logits", "unbiased logits"), ("target", "recorded optimum"),
                         ("prior", "recorded prior"), ("fitted", "fitted residual"),
                         ("surface", "conditional projection"), ("tokens", "teacher replay tokens")):
        broken = {**fake, name: fake[name].copy()}
        broken[name].flat[-1] += 1
        with pytest.raises(ValueError, match=reason):
            audit.replay(broken, stats, before, before, projected)
    fake["high"][0, 1] += 1
    with pytest.raises(ValueError, match="histogram replay"):
        audit.decisions(fake, stats)
    # Use ordinary public length-five prompts to smoke-test every deployment rule.
    ops, lengths, *_ = task.challenges(rng("fixture"))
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
    item.update(coverage=1., tp=500, fn=172, items=21, numerators=numerators(np.full(21, 32), np.ones(21)))
    for k in (1, 4, 16, 64):
        item[f"pass@{k}"] = float(pass_table(128, k)[32])
    item["per_item_covered"] = "1"*21
    rungs = {t: item for t in comparison.RUNGS}
    rungs["all"] = {**item, "items": 63, "tp": 1500, "fn": 516,
                    "numerators": numerators(np.full(63, 32), np.ones(63))}
    rungs["all"]["per_item_covered"] = "1"*63
    ranks = {"weights": {"w": 2.}, "activations": {"all": 1.5}}
    stress = {}
    for n in comparison.WIDTHS:
        size = 63*(128//n)
        bins = {name: dict(hits=0, groups=0, items=0, expected_hits=0.)
                for name in ("low", "high", "boundary")}
        stress[str(n)] = dict(groups=size, tp=size//4, fn=0, fp=0, tn=size-size//4,
                              predicted_accuracy=.25, predicted_acceptance=.26, acceptance=(size//4)/size,
                              strata=bins, bounded=True, predicted_gap=.01, gap=0., accuracy=(size//4)/size)
    rules = ("rank", "cap", "short5", "copy25", "perfect", "fallback")
    base = {"arm": "initial", "g": 0, "deployment_flops": BUDGET, "rungs": rungs, "ranks": ranks,
            "early_calls": 99, "stress": {r: stress for r in rules}, "proposal": {r: {"gap": 0} for r in rules}}
    cells = [base] + [{**base, "g": g, "arm": arm, "deployment_flops": (g+1)*BUDGET,
                       "stress": stress, "training": {"selected_valid": 30, "learned": 31, "selected": {"acceptance": .5}}}
                      for arm in design.ARMS+design.SEARCH for g in range(1, design.K+1)]
    for cell in cells:
        arm = cell["arm"]
        if arm in design.PROJECTED:
            cell["projection"] = {"rows": 40, "all": [.6]*40, "error": 1e-8, "alias_change": 0.,
                                  "initial_H": [1.]*40, "H": [1.]*40, "multiplier": [1.]*40,
                                  "target_error": 0., "old_error": 0., "offset_rank": 4., "surface_rank": 2.}
        size = 63*128*(1+cell["g"] if arm in design.SEARCH else 1)
        cell.update(checks=size, grade_draws=0 if arm.endswith("perfect") else size*195)
        if not cell["g"]:
            cell.update(all_search_checks=size*(1+design.K), all_search_grades=size*195*(1+design.K))
    for seed in design.SEEDS:
        (tmp_path/str(seed)).mkdir()
        write(tmp_path/str(seed)/"rows.json", cells)
        folder = tmp_path/str(seed)
        data = dict(p=np.full(63, .25), coverage=np.ones(63), successes=np.full(63, 32))
        valid = np.tile(np.arange(128) < 32, (63, 1))
        truth = np.repeat(valid[:, :, None], 6, axis=-1)
        np.savez(folder/"initial.npz", **data, valid=truth, **{"grades_"+r: truth for r in rules})
        for arm in design.ARMS+design.SEARCH:
            for g in range(1, 6):
                record = {"valid": valid} if arm in design.ARMS else {"index": np.zeros(valid.shape, int)}
                np.savez(folder/f"{arm}_{g}.npz", **data, **record)
    result = report.analyze(tmp_path)
    assert len(encode(result)) and len(result["contrasts"]) == 90
    assert result["passed_of_90"] == 0 and not result["numeric_gates"]
    assert result["sampling"]["pass"] and not result["discovery"]["pass"]
    assert result["projection"]["pass"] and result["projection"]["arms"]["keep"]["rows"] == 3200
    gate = {(s, r["arm"], r["g"]): deepcopy(r) for s in design.SEEDS for r in cells}
    row = gate[design.SEEDS[2], "keep", 1]["projection"]
    assert result["equality"]["pass"] and not result["moments"]["pass"]
    assert result["equality"]["checked"] == 15120 and result["recounted"] == 1296
    changed = gate[705, "raw", 3]["rungs"]["all"]["numerators"]
    changed["coverage"] -= 1
    with pytest.raises(ValueError, match="numerator"):
        report.recount(tmp_path, gate, design)
    changed["coverage"] += 1
    row["initial_H"][3] = .5
    with pytest.raises(ValueError, match="different initial|broken alias"):
        report.moments(gate)
    row["initial_H"][3] = 1.
    np.savez(tmp_path/"705"/"raw_3.npz", p=np.full(63, .25+9e-9), coverage=np.ones(63))
    np.savez(tmp_path/"705"/"half_3.npz", p=np.full(63, .25-9e-9), coverage=np.ones(63))
    assert not report.equality(tmp_path, gate)["pass"]
    for key in ("error", "old_error", "target_error"):
        row[key] = 1.01e-5
        assert not report.projection(gate)["pass"]
        row[key] = float("nan")
        with pytest.raises(ValueError, match="invalid projection errors"):
            report.projection(gate)
        row[key] = 0.
    assert result["sampling"]["checks"] == 5184
    assert len(result["guards"]["checks"]) == 96
    assert result["guards"]["checks"][0]["sample_gaps"] == [0., 0.]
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
