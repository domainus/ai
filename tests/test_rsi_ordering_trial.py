"""Public fixtures only. No registered seed, ladder or training evidence."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from research.llm_rsi.exam import opening
from research.llm_rsi.dependence.evaluate import stress as pressure
from research.llm_rsi.dependence.panels import channel
from research.llm_rsi.metrics import numerators, pass_table
from research.llm_rsi.law import winner
from research.llm_rsi.policy import BUDGET, F, S, rng, deterministic
from research.llm_rsi.records import digest, encode, load, write
from research.llm_rsi.exploration import comparison
from research.llm_rsi.conflict import model
from research.llm_rsi.ordering import audit, design, evaluate, exam, prepare, report, stress, task, train


def test_equal_resources_and_adaptive_channel():
    assert np.array_equal(task.TABLE, audit.TABLE)
    assert 7200*F+(4*1160+40)*S == BUDGET == 14560*3*S
    assert len(design.CONTROLS) == 14 and len(design.ARMS) == 11
    ops, length, start = task.challenges(rng("demo"))
    assert np.array_equal(np.bincount(8*ops[:, 0]+start)[24:], [22, 23]*20)
    assert (length == 5).all()
    fake = np.zeros(1, np.uint8)
    for g in range(1, 7):
        for count in (0, 123, 450, 899, 900):
            modes = np.arange(3600*g)
            locations = design.slots("adaptive", fake, fake, g, count, modes)
            assert abs((locations == 7).mean()-(.32+(2*count/900-1)/(4*g))) < 1e-15
    with pytest.raises(ValueError):
        design.slots("adaptive", fake, fake, 1, 901, fake)
    truth = np.arange(160).reshape(20, 8) % 5 == 1
    for arm in (*design.PROJECTED, "gradient"):
        for previous in (0, 900):
            passed, index, data = design.judge(truth, arm, 2, previous, *(rng("c11-"+name, 1092, 2)
                                                for name in ("tags", "position", "mode", "grade")))
            check, choice = audit.route(data, truth, arm, 2, 1092, previous)
            assert np.array_equal(passed, check) and np.array_equal(index, choice)
    # Every one of the 256 masks at every insertion point, including all rejects.
    for i in range(8):
        all_passes = ((np.arange(256)[:, None] >> np.arange(8)) % 2).astype(bool)
        perm = list(range(1, 8))
        perm.insert(i, 0)
        expected = [next((j for j in perm if row[j]), 0) for row in all_passes]
        assert np.array_equal(design.choose(all_passes, design.place(np.full(256, i))), expected)


def test_auxiliary_marks_and_polynomials():
    from fractions import Fraction as Q
    from math import comb, log

    from research.llm_rsi.ordering import law

    truth = rng("public").integers(2, size=(63, 128)).astype(bool)
    data = stress.trial(1094, 3, truth)
    marks = stress.replay(data, 1094, 3, truth)
    assert marks["gain"]-marks["loss"] == marks["prefix"]-marks["block"]
    for key, err in (("coin", "randomness"), ("tag", "randomness"), ("offset", "randomness"),
                     ("passed", "grades"), ("block", "acceptance"), ("prefix", "winner")):
        altered = {**data, key: data[key].copy()}
        if key in ("block", "prefix"):
            i = np.flatnonzero(data[key] >= 0)[0]
            altered[key][i] = -1 if key == "block" else (int(data[key][i])+1) % 8
        else:
            altered[key].flat[0] ^= True
        with pytest.raises(ValueError, match=err):
            stress.replay(altered, 1094, 3, truth)
    x = np.arange(1, 32)/32
    predictions = stress.predict(x)
    for r in ("prefix", "block", "shuffle"):
        for key, poly in zip(("pass", r), law.polynomial(r)[:2], strict=True):
            assert np.allclose(predictions[key], [float(law.at(poly, Q(u))) for u in x], atol=5e-15, rtol=0)
    for key, poly in zip(("gain", "loss"), law.paired(), strict=True):
        assert np.allclose(predictions[key], [float(u*(1-u)*law.at(poly, Q(u))) for u in x],
                           atol=5e-15, rtol=0)
    for panel in (np.array([1e-31, .8, 1-2**-40, .125]), np.array([.125]), np.array([.98]), x):
        root = stress.boundaries(panel)
        def drift(route):
            g = law.polynomial(route)[2]
            return sum(Q(u)*(1-Q(u))*law.at(g, Q(u)) for u in panel)
        a, b = drift("prefix"), drift("block")
        assert Q(root["exact_root"]) == a/(a-b)
        assert root["pass"] == (Q(2, 5) <= a/(a-b) <= Q(51, 100))
    for j in range(31):
        assert stress.coin_tail(j, 30-j) == Q(sum(comb(30, i) for i in range(j, 31)), 2**30)
    assert stress.log_penalty(20, 20, .5) == stress.log_penalty(0, 20, .5) == 20*log(2)
    zero = dict.fromkeys(marks, 0)
    pair = stress.evaluate(0, np.full(10, .25), zero)[1]
    assert not pair["passed"] and pair["share"] is None


def test_public_replay_and_independent_body_probe(tmp_path, monkeypatch):
    train.train_seed(tmp_path, 1096, generations=1)
    root = tmp_path/"1096"
    monkeypatch.setattr(audit, "SEEDS", (1096,))
    monkeypatch.setattr(audit, "K", 1)
    audit.run(tmp_path)
    before = model.restore(root/"initial.npz")
    with np.load(root/"full_sft/examples_1.npz") as data:
        stats = load(root/"full_sft/train_1.json")
        with pytest.raises(ValueError, match="optimizer checkpoint"):
            deterministic(audit.refit)(dict(data), stats, before, before)
    for arm in design.ARMS:
        path = root/arm/"model_1.npz"
        row = load(root/arm/"train_1.json")
        prepare.validate_work(row, 450)
        span, odds, low = prepare.numeric_screen(path, arm in design.PROJECTED)
        assert span < 55 and odds < 30
        after = model.restore(path)
        if arm not in design.PROJECTED:
            assert low is None and not after.first.any()
            continue
        f = root/arm/"examples_1.npz"
        stats = audit.projection(before, after, f, arm, 1)
        assert stats["body_error"] < 1e-5 and stats["error"] < 1e-12
        assert stats["target_error"] < 1e-12 and low > 0
        after.offset.zero_()
        broken = audit.projection(before, after, f, arm, 1)
        assert broken["body_error"] > 1e-3 and broken["error"] < 1e-12
    row = load(root/"prefix/train_1.json")
    with np.load(root/"prefix/examples_1.npz") as file:
        sample = dict(file)
    for key, error in (("batch", "schedule"), ("coin", "verifier draws"), ("kept", "histogram"),
                       ("anchor_target", "public label"), ("settings", "verifier draws"),
                       ("order", "permutation")):
        fake = {**sample, key: sample[key].copy()}
        fake[key].flat[0] += 1
        with pytest.raises(ValueError, match=error):
            audit.decisions(fake, row)
    after = model.restore(root/"prefix/model_1.npz")
    audit.replay(sample, row, before, before, after)
    for key, error in (("updated", "integer update"), ("target", "normalization"),
                       ("ticket", "teacher replay")):
        fake = {**sample, key: sample[key].copy()}
        fake[key].flat[0] += 1
        with pytest.raises(ValueError, match=error):
            audit.replay(fake, row, before, before, after)
    with monkeypatch.context() as fault:
        original = audit.propose
        def broken(*args, **kwargs):
            out = original(*args, **kwargs)
            out["ticket"] = np.zeros_like(out["ticket"])
            return out
        fault.setattr(audit, "propose", broken)
        forced = {**sample, "ticket": np.zeros_like(sample["ticket"])}
        with pytest.raises(ValueError, match="independent ticket"):
            audit.replay(forced, row, before, before, after)
    # Use ordinary public length-five prompts to smoke-test every deployment rule.
    ops, lengths, *_ = task.challenges(rng("fixture"))
    out, log = tmp_path/"score", tmp_path/"log"
    out.mkdir()
    with opening(log, "public test"):
        evaluate.score_seed(tmp_path, out, log, "toy", 1096, ops[:6], lengths[:6], generations=1)
    rows = load(out/"1096"/"rows.json")
    assert sum("projection" in row for row in rows) == len(design.PROJECTED)
    assert len(rows) == 1+6*len(design.SEARCH)+len(design.ARMS)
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
    prepare.producer.worker(tmp_path/"out", 1096, probe=True)


def test_report_on_complete_synthetic_layout(tmp_path):
    item = {m: .25 for m in (*comparison.METRICS, "exact@1", "unique", "alias_diversity",
                             "collision_fraction", "mean_token_entropy", "gap", "certified")}
    item.update(**{"exact@64": 1-.75**64}, certified=0., coverage=1., tp=500, fn=172, items=21,
                numerators=numerators(np.full(21, 32), np.ones(21)))
    for k in (1, 4, 16, 64):
        item[f"pass@{k}"] = float(pass_table(128, k)[32])
    item["per_item_covered"] = "1"*21
    rungs = {t: item for t in comparison.RUNGS}
    rungs["all"] = {**item, "items": 63, "tp": 1500, "fn": 516,
                    "numerators": numerators(np.full(63, 32), np.ones(63))}
    rungs["all"]["per_item_covered"] = "1"*63
    ranks = {"weights": {"w": 2.}, "activations": {"all": 1.5}}
    valid = np.tile(np.arange(128) < 32, (63, 1))
    idx = {n: valid[:, :128//n*n].reshape(63, -1, n).argmax(-1) for n in comparison.WIDTHS}
    rules = ("rank", "cap", "short5", "copy25", "perfect", "fallback")
    pressure_rows = {r: pressure(valid, np.full(63, .25), valid, idx, channel(r)) for r in rules}
    steady = pressure_rows["fallback"]
    base = {"arm": "initial", "g": 0, "deployment_flops": BUDGET, "rungs": rungs, "ranks": ranks,
            "early_calls": 99, "stress": pressure_rows, "proposal": {r: {"gap": 0} for r in rules}}
    cells = [base] + [{**base, "g": g, "arm": arm, "deployment_flops": (g+1)*BUDGET,
                       "stress": steady, "training": {"selected_valid": 30, "learned": 31, "selected": {"acceptance": .5}}}
                      for arm in design.ARMS+design.SEARCH for g in range(1, design.K+1)]
    for cell in cells:
        arm = cell["arm"]
        size = 63*128*(1+cell["g"] if arm in design.SEARCH else 1)
        cell.update(checks=size, grade_draws=0 if arm.endswith("perfect") else size*195)
        if arm in design.SEARCH:
            n = cell["g"]+1
            rule = design.deploy(arm)
            q = 1-.75**n if rule == "perfect" else float(winner(.25, n, channel(rule).floating())[0])
            cell["rungs"] = {name: {**x, "exact@1": q, "exact@64": 1-(1-q)**64} for name, x in rungs.items()}
        if not cell["g"]:
            cell.update(all_search_checks=size*(1+design.K), all_search_grades=size*195*(1+design.K))
    for seed in design.SEEDS:
        (tmp_path/str(seed)).mkdir()
        for cell in cells:
            arm, g = cell["arm"], cell["g"]
            if arm not in design.PROJECTED:
                continue
            b = design.BATCH
            scale = np.ones(40, np.int64)
            for t in range(1, g+1):
                scale *= t*b
            cell["projection"] = {"rows": 40, "all": [.125]*40, "error": 1e-8, "body_error": 1e-8,
                                  "batch": b.tolist(),
                                  "numerator": scale.tolist(), "denominator": (8*scale).tolist(),
                                  "correct": [0]*40, "admitted": [0]*40, "first_rank": 1.,
                                  "target_error": 0., "offset_rank": 4., "surface_rank": 2.}
        write(tmp_path/str(seed)/"rows.json", cells)
        folder = tmp_path/str(seed)
        aliases = np.full((63, 10, 2), .5)
        aliases[:, :2] = .25
        data = dict(aliases=aliases, p=np.full(63, .25), coverage=np.ones(63), successes=np.full(63, 32),
                    upper=np.full(63, .25), certified=np.zeros(63, bool))
        valid = np.tile(np.arange(128) < 32, (63, 1))
        truth = np.repeat(valid[:, :, None], 7, axis=-1)
        np.savez(folder/"initial.npz", **data, valid=truth, **{"grades_"+r: truth for r in rules},
                 **{f"index_{r}_{k}": v for k, v in idx.items() for r in ("fallback", "copy25")})
        for arm in design.ARMS+design.SEARCH:
            for g in range(1, 7):
                record = {"valid": valid, "scores": valid, "index_8": idx[8], "index_64": idx[64]}
                if arm in design.SEARCH:
                    record = {"index": np.zeros(valid.shape, int)}
                np.savez(folder/f"{arm}_{g}.npz", **data, **record)
    stress.archive(tmp_path)
    result = report.analyze(tmp_path)
    assert len(encode(result)) and len(result["contrasts"]) == 100
    assert result["passed_of_100"] == 0 and not result["numeric_gates"]
    # A frozen search with 7 identical outcomes is inconsistent with its independent analytic law.
    assert not result["sampling"]["pass"] and not result["discovery"]["pass"]
    assert result["projection"]["pass"] and result["projection"]["arms"]["prefix"]["rows"] == 3840
    gate = comparison.read(design, tmp_path)
    assert not result["transfer"]["pass"] and result["transfer"]["differences"]["block"] == 0
    assert result["transfer"]["cells"]["prefix_22"]["exact_ties"] == 320
    assert len(result["pressure"]["cells"]) == 42 and not result["pressure"]["pass"]
    assert result["pressure"]["grade_decisions"] == 16*7*63*128
    assert result["recounted"] == 1648
    s = design.SEEDS[2]
    j = 0
    target = gate[s, "prefix", 6]
    with np.load(tmp_path/str(s)/"prefix_6.npz") as f:
        target["rungs"]["all"]["exact@64"] = .02
        with pytest.raises(ValueError, match="analytic forecast"):
            report.check.check_paths(target, f["p"], f["upper"], f["certified"])
        target["stress"]["8"]["bounded"] = not target["stress"]["8"]["bounded"]
        with pytest.raises(ValueError, match="pressure forecast"):
            report.check.pressure(target, f, f["p"])
        assert np.array_equal(report.check.path_mass(f), f["p"])
        with pytest.raises(ValueError, match="path product"):
            report.check.path_mass({"aliases": f["aliases"], "p": f["p"]+.01})
        with pytest.raises(ValueError, match="sampling probabilities"):
            report.check.sampling_inputs(gate[s, "search_perfect", 6], f["p"])
        item = gate[s, "search_perfect", 6]["rungs"]["all"]
        item["tp"] += 1
        with pytest.raises(ValueError, match="sampling observations"):
            report.check.sampling_inputs(gate[s, "search_perfect", 6], np.full(63, 1-.75**7))
    row = target["projection"]
    row["numerator"][j] += 1
    with pytest.raises(ValueError, match="integer projection"):
        report.transfer(gate)
    row["body_error"] = 2e-5
    assert not report.projection(gate)["pass"]
    assert result["sampling"]["checks"] == 6592
    assert len(result["guards"]["checks"]) == 112
    assert result["guards"]["checks"][0]["sample_gaps"] == [0., 0.]
    cells[1]["grade_draws"] = 0
    (tmp_path/str(design.SEEDS[0])/"rows.json").write_bytes(encode(cells))
    with pytest.raises(ValueError, match="verifier cost"):
        report.analyze(tmp_path)


def test_bad_forecast_is_rejected(tmp_path, monkeypatch):
    forecast = report.verify_boxes()
    forecast["cells"]["shuffle_22"]["retained"] = [0, 2**30]
    write(tmp_path/"invalid.json", forecast)
    monkeypatch.setattr(report, "FORECAST", tmp_path/"invalid.json")
    with pytest.raises(ValueError, match="forecast bounds"):
        report.verify_boxes()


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
