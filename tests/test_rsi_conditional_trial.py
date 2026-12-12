"""Public fixtures only. No registered seed, ladder or training evidence."""

from pathlib import Path
import sys

import numpy as np
import pytest

from research.llm_rsi.exam import opening
from research.llm_rsi.dependence.evaluate import stress as pressure
from research.llm_rsi.dependence.panels import channel, panel, decide
from research.llm_rsi.metrics import numerators, pass_table
from research.llm_rsi.law import winner
from research.llm_rsi.policy import BUDGET, F, S, rng, deterministic
from research.llm_rsi.records import digest, encode, load, write
from research.llm_rsi.exploration import comparison
from research.llm_rsi.signed import recount
from research.llm_rsi.cadence.prepare import numeric_screen
from research.llm_rsi.temporal import retention
from research.llm_rsi.parity import model
from research.llm_rsi.conditional import audit, design, evaluate, exam, experiment, prepare, report, stress, task, train


def test_equal_resources_and_all_credit_masks():
    assert np.array_equal(task.TABLE, audit.TABLE)
    assert 7200*F+(4*1160+40)*S == BUDGET == 14560*3*S
    assert 7200*F+4*1170*S == BUDGET
    assert len(design.CONTROLS) == 19 and len(design.ARMS) == 16
    ops, length, start = task.challenges(rng("demo"))
    assert np.array_equal(np.bincount(8*ops[:, 0]+start)[24:], [22, 23]*20)
    assert (length == 5).all()
    passed = (np.arange(256)[:, None] >> np.arange(8)) % 2 == 1
    y = rng("tally").integers(8, size=passed.shape, dtype=np.uint8)
    ids = np.arange(256) % 40
    actual = design.evidence(ids, y, passed, np.ones_like(y))
    expected = np.zeros_like(actual)
    for i, mask in enumerate(passed):
        for j, yes in enumerate(mask):
            expected[ids[i], y[i, j]] += 1 if yes else -1
    assert np.array_equal(actual, expected)


def test_conditional_assignment_and_paired_reflection():
    ids = np.repeat(np.arange(24, 64), design.BATCH).astype(np.uint8)
    state = rng("counts").integers(8, size=(900, 8), dtype=np.uint8)
    passed = rng("passes").random((900, 8)) < .5
    changes = {}
    for arm in design.PROJECTED:
        h = design.prior(arm)
        w, extra = design.allocate(arm, ids, state, passed, h, rng("private"), rng("priority"))
        assert (w.sum(), w.dtype) == (7200, np.uint8)
        if arm != "quota":
            assert w.max() <= 2
            total = design.evidence(ids-24, state, np.ones_like(passed), w)
            expected = design.evidence(ids-24, state, np.ones_like(passed), np.ones_like(w))
            assert np.array_equal(total, expected)
        changes[arm] = design.evidence(ids-24, state, passed, w)
    assert np.array_equal(changes["down"]+changes["up"], 2*changes["signed"])
    assert np.array_equal(changes["switch90"], changes["up"])
    assert not np.array_equal(changes["switch"], changes["up"])


def test_prohibit_missing_archive(tmp_path):
    config = prepare.producer.config()["source"]
    names = ("forecast.json", "forecast.py", "FORECAST.md")
    for name in names:
        key = "research/llm_rsi/conditional/"+name
        assert key in config and key not in prepare.STAGE
    trial = {"files": {str(i): "bad" for i in range(22)}}
    with pytest.raises(ValueError, match="original forecast archive"):
        experiment.require_archive(tmp_path, trial)


def test_coupled_copy_panels_and_strict_empty_gate():
    for b in (15, 16):
        args = 81994, 0, b, np.arange(20000)
        tape = stress.trial(*args)
        net = stress.replay(tape, *args)
        assert np.array_equal(tape["weights"].sum(-1), np.full(net.shape, b))
        assert all(stress.compare(values, 0, b, r)["pass"] for values, r in zip(net, stress.RULES))
        assert np.all(np.diff((net.astype(int)**3).mean(1)) > 0)
        for name, msg in (("coin", "randomness"), ("order", "randomness"), ("first", "grade order"),
                          ("net", "increment"), ("weights", "weights"), ("yes", "pattern")):
            copy = {**tape, name: tape[name].copy()}
            copy[name].flat[0] ^= 1
            with pytest.raises(ValueError, match=msg):
                stress.replay(copy, *args)
        tape["order"][2] = tape["order"][0]
        with pytest.raises(ValueError, match="randomness"):
            stress.replay(tape, *args)
        empty = 81992, 0, b, np.arange(0)
        raw = stress.trial(*empty)
        assert not stress.replay(raw, *empty).size
        assert not stress.compare(np.array([], int), 0, b, "down")["pass"]


def test_refinement_service_order(monkeypatch):
    from types import SimpleNamespace

    word = 1 << 64
    first = np.full(7200, 0, np.uint64)
    first[:2] = (65*word)//513
    more = np.array([0, word-1], np.uint64)
    generator = SimpleNamespace(random_raw=lambda n: first if n == len(first) else more)
    monkeypatch.setattr(audit, "rng", lambda *_: SimpleNamespace(bit_generator=generator))
    tokens = np.zeros((900, 8, 10), np.uint8)
    tokens[0, 1, 0] = 1
    scores = np.zeros((40, 8), int)
    scores[0, 0] = 1
    data = {"ticket": first.reshape(900, 8), "refinements": np.array([[0, 0], [1, word-1]], np.uint64),
            "tokens": tokens}
    ids = np.full(900, 24)
    audit.ticket_intervals(data, 1, 1, ids, scores)
    data["refinements"][:, 0] = [1, 0]
    tokens[0, :2, 0] = [1, 0]
    with pytest.raises(ValueError, match="refinement order"):
        audit.ticket_intervals(data, 1, 1, ids, scores)


def test_public_replay_and_independent_body_probe(tmp_path, monkeypatch):
    train.train_seed(tmp_path, 1496, generations=1)
    root = tmp_path/"1496"
    monkeypatch.setattr(audit, "SEEDS", (1496,))
    monkeypatch.setattr(audit, "K", 1)
    audit.run(tmp_path)
    assert audit.first_screen(tmp_path)["odds"] < 30
    before = model.restore(root/"initial.npz")
    with np.load(root/"full_sft/examples_1.npz") as data:
        stats = load(root/"full_sft/train_1.json")
        with pytest.raises(ValueError, match="optimizer checkpoint"):
            deterministic(audit.refit)(dict(data), stats, before, before)
    for arm in design.ARMS:
        path = root/arm/"model_1.npz"
        row = load(root/arm/"train_1.json")
        prepare.validate_work(row, 450)
        span, odds, low = numeric_screen(path, arm in design.PROJECTED)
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
    row = load(root/"down/train_1.json")
    with np.load(root/"down/examples_1.npz") as file:
        sample = dict(file)
    for key, error in (("batch", "schedule"), ("coin", "rate or draw"), ("updated", "credit update"),
                       ("anchor_target", "public label"), ("order", "grader priority"),
                       ("credit", "allocated credits"), ("credit_order", "private order"),
                       ("credit_coin", "private coins")):
        fake = {**sample, key: sample[key].copy()}
        fake[key].flat[0] += 1
        with pytest.raises(ValueError, match=error):
            audit.decisions(fake, row, sample["first"])
    after = model.restore(root/"down/model_1.npz")
    audit.replay(sample, row, before, before, after)
    for key in ("first_mass", "first_w", "first_logits", "ticket", "target", "surface", "body_prior"):
        with pytest.raises(ValueError, match=f"layout {key}"):
            audit.replay({**sample, key: sample[key][:, :1]}, row, before, before, after)
    for key in ("ticket", "refinements"):
        inactive = {**row, "arm": "gradient", "g": 2}
        with pytest.raises(ValueError, match=f"layout {key}"):
            audit.replay({**sample, key: np.array([])}, inactive, before, before, after)
    for key, error in (("updated", "integer update"), ("target", "normalization"),
                       ("ticket", "ticket stream")):
        fake = {**sample, key: sample[key].copy()}
        fake[key].flat[0] += 1
        with pytest.raises(ValueError, match=error):
            audit.replay(fake, row, before, before, after)
    fake = {**sample, "tokens": sample["tokens"].copy()}
    fake["tokens"][..., 1:] = 0
    with pytest.raises(ValueError, match="continuation action"):
        audit.replay(fake, row, before, before, after)
    fake = {**sample, "entropy": sample["entropy"].copy()}
    fake["entropy"][88, 7, 9] += 1
    with pytest.raises(ValueError, match="prefix 9 entropy"):
        audit.replay(fake, row, before, before, after)
    # Use ordinary public length-five prompts to smoke-test every deployment rule.
    ops, lengths, *_ = task.challenges(rng("fixture"))
    out, log = tmp_path/"score", tmp_path/"log"
    out.mkdir()
    with opening(log, "public test"):
        evaluate.score_seed(tmp_path, out, log, "toy", 1496, ops[:63], lengths[:63], generations=1)
    rows = load(out/"1496"/"rows.json")
    with np.load(out/"1496"/"initial.npz") as data:
        recount.decode(data, initial=True)
    with np.load(out/"1496"/"down_1.npz") as data:
        recount.decode(data, initial=False)
    for g in (0, 1):
        args = 1496, g, 16, stress.inputs(out, 1496, g)
        assert len(stress.replay(stress.trial(*args), *args)) == 3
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
    prepare.producer.worker(tmp_path/"out", 1496, probe=True)


def test_independent_alias_guard():
    raw = {"embedding.weight": np.zeros((16, 32)), "norm.weight": np.ones(32),
           "surface": np.full((64, 8), .5)}
    assert audit.alias_screen(raw, True) == 0
    raw["surface"][24, 3] = 1.-2e-16
    with pytest.raises(ValueError, match="probability range"):
        audit.alias_screen(raw, True)
    raw["embedding.weight"][[1, 9], 0] = (3.8, -3.8)
    with pytest.raises(ValueError, match="alias logit separation"):
        audit.alias_screen(raw, False)


def test_report_on_complete_synthetic_layout(tmp_path, monkeypatch):
    for module in (design, report, report.check, stress):
        monkeypatch.setattr(module, "SEEDS", tuple(range(81001, 81017)))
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
    measures = dict(unique=np.full(63, 1/32), mean_token_entropy=np.full(63, .25),
                    collision_fraction=np.ones(63), alias_diversity=np.ones(63), path_kl=np.zeros(63))
    for rung in rungs.values():
        rung.update({name: float(value.mean()) for name, value in measures.items()})
    spectra = {"s_"+name: np.ones(2) for name in retention.WEIGHTS}
    ranks = {"weights": dict.fromkeys(retention.WEIGHTS, 2.), "activations": {"all": 1.}}
    valid = np.tile(np.arange(128) < 32, (63, 1))
    rules = ("rank", "cap", "short5", "copy25", "perfect", "fallback")
    base = {"public_probe": {"deployed": np.full((40, 16), 1/16).tolist()}, "arm": "initial", "g": 0,
            "deployment_flops": BUDGET, "rungs": rungs, "ranks": ranks,
            "proposal": {r: {"gap": 0} for r in rules}}
    cells = [base] + [{**base, "g": g, "arm": arm, "deployment_flops": (g+1)*BUDGET,
                       "training": {"selected_valid": 450, "learned": 31, "selected": {"acceptance": .5, "tp": 29}}}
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
            ids = np.arange(24, 64)
            truth = audit.TABLE[ids//8, ids % 8]
            scores = design.prior(arm)
            mass = [x/y for x, y in (report.ratio(row, i) for row, i in zip(scores, truth))]
            gap = np.where(scores[np.arange(40), truth] > 0, scores.max(1), -scores.max(1))
            cell["projection"] = {"rows": 40, "all": mass, "error": 1e-8, "body_error": 1e-8,
                                  "batch": b.tolist(), "scores": scores.tolist(), "margins": gap.tolist(),
                                  "first_rank": 1., "target_error": 0., "offset_rank": 4., "surface_rank": 2.}
        folder = tmp_path/str(seed)
        aliases = np.full((63, 10, 2), .5)
        aliases[:, :2] = .25
        np.savez(folder/"favorite.npz", favorite=np.zeros(63, int), matched=np.ones(63, bool))
        logits = np.zeros((63, 10, 16))
        logits[:, :2, [0, 8]] = np.log(7)
        logits[:, 2:, [0, 8]] = 100.
        data = dict(**measures, **spectra, activations=np.ones((63, 10, 1)), s_activations_all=np.array([np.sqrt(504)]),
                    path_logits=logits, aliases=aliases, p=np.full(63, .25), coverage=np.ones(63),
                    successes=np.full(63, 32), upper=np.ones(63), certified=np.zeros(63, bool))
        truth = np.repeat(valid[:, :, None], 7, axis=-1)
        ordinary = panel(valid, 450, rng("c15-eval-grades", seed))
        extra = panel(truth[:, :, 1:], 450, rng("c15-search", seed))
        pool = {k: np.concatenate((v[:, :, None], extra[k]), 2) for k, v in ordinary.items()}
        grades = {r: truth if r == "perfect" else decide(r, pool)[0] for r in rules}
        pool["first_decision"] = decide("fallback", pool)[1]
        ordinary["first_decision"] = pool["first_decision"][:, :, 0]
        ids = {r: {n: q[:, :128//n*n, 0].reshape(63, -1, n).argmax(-1) for n in comparison.WIDTHS}
               for r, q in grades.items()}
        stats = {r: pressure(valid, data["p"], grades[r][:, :, 0], ids[r], channel(r)) for r in rules}
        base["early_calls"] = float(ordinary["first_decision"].mean())
        base["stress"] = stats
        np.savez(folder/"initial.npz", **data, **pool, valid=truth,
                 entropy=np.full((*truth.shape, 10), .25), kl=np.zeros((*truth.shape, 10)), tokens=np.zeros((63, 128, 7, 10), np.uint8),
                 **{"grades_"+r: grades[r] for r in rules},
                 **{f"index_{r}_{k}": v for r in ("fallback", "copy25") for k, v in ids[r].items()})
        for row in cells[1:]:
            arm, g = row["arm"], row["g"]
            rule = design.deploy(arm)
            dest = folder/f"{arm}_{g}.npz"
            if arm in design.SEARCH:
                np.savez(dest, **data, index=grades[rule][:, :, :g+1].argmax(-1))
                continue
            row.update(stress=stats[rule], early_calls=base["early_calls"])
            if g > 1:
                dest.hardlink_to(folder/f"{arm}_1.npz")
                continue
            if arm not in ("down", "perfect"):
                dest.hardlink_to(folder/"down_1.npz")
                continue
            noise = ordinary if rule != "perfect" else {}
            np.savez(dest, **data, **noise, entropy=np.full((63, 128, 10), .25),
                     kl=np.zeros((63, 128, 10)), tokens=np.zeros((63, 128, 10), np.uint8), valid=valid,
                     scores=grades[rule][:, :, 0], index_8=ids[rule][8], index_64=ids[rule][64])
        write(folder/"rows.json", cells)
    stress.archive(tmp_path)
    result = report.analyze(tmp_path)
    assert len(encode(result)) and len(result["contrasts"]) == 125
    assert result["passed_of_125"] == 0 and not result["numeric_gates"]
    # A frozen search with 7 identical outcomes is inconsistent with its independent analytic law.
    assert not result["sampling"]["pass"] and not result["discovery"]["pass"]
    assert result["projection"]["pass"] and result["projection"]["arms"]["down"]["rows"] == 3840
    gate = comparison.read(design, tmp_path)
    assert not result["transfer"]["pass"] and result["transfer"]["gains"]["down-up@mass"]["gain"] == 0
    assert len(result["transfer"]["cells"]) == 22
    assert len(result["pressure"]["rows"]) == 42 and result["pressure"]["pass"]
    assert result["pressure"]["grade_decisions"] == 16*7*63*96*31
    assert result["recounted"] == 2128
    assert result["replayed"] == {"panels": 12515328, "votes": 2440488960, "ambiguous_alias_pairs": 0}
    s = design.SEEDS[2]
    j = 0
    target = gate[s, "down", 6]
    with np.load(tmp_path/str(s)/"down_6.npz") as f:
        target["rungs"]["all"]["unique"] = .25
        with pytest.raises(ValueError, match="retention unique"):
            retention.verify(target, f)
        target["rungs"]["all"]["unique"] = 1/32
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
    row["margins"][j] += 1
    with pytest.raises(ValueError, match="score margins"):
        report.transfer(gate)
    row["body_error"] = 2e-5
    assert not report.projection(gate)["pass"]
    assert result["sampling"]["checks"] == 8512
    assert len(result["guards"]["checks"]) == 112
    with np.load(tmp_path/str(design.SEEDS[0])/"initial.npz") as f:
        bits = f["grades_fallback"][:, :, 0]
        check = []
        for n in (8, 64):
            view = bits.reshape(-1, n)
            accuracy = valid.reshape(-1, n)[np.arange(len(view)), view.argmax(-1)]
            check.append((int(view.any(-1).sum())-int(accuracy.sum()))/len(view))
        assert result["guards"]["checks"][0]["sample_gaps"] == check
    cells[1]["grade_draws"] = 0
    (tmp_path/str(design.SEEDS[0])/"rows.json").write_bytes(encode(cells))
    with pytest.raises(ValueError, match="verifier cost"):
        report.analyze(tmp_path)
