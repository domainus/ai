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
from research.llm_rsi.cadence import model
from research.llm_rsi.censored import deploy, support
from research.llm_rsi.censored import audit, design, evaluate, exam, experiment, prepare, report, stress, task, train


def test_equal_resources_and_proposals():
    assert np.array_equal(task.TABLE, audit.TABLE)
    assert 7200*F+(4*1160+40)*S == BUDGET == 14560*3*S
    assert 7200*F+4*1170*S == BUDGET
    assert len(design.CONTROLS) == 19 and len(design.ARMS) == 16
    ops, length, start = task.challenges(rng("demo"))
    assert np.array_equal(np.bincount(8*ops[:, 0]+start)[24:], [22, 23]*20)
    assert (length == 5).all()
    assert len(set(design.CONTROLS)) == 19 and "spread" not in design.CONTROLS


def test_prohibit_missing_archive(tmp_path):
    config = prepare.producer.config()["source"]
    names = ("forecast.json", "forecast.py", "FORECAST.md")
    for name in names:
        key = "research/llm_rsi/censored/"+name
        assert key in config and key not in prepare.STAGE
    trial = {"files": {str(i): "bad" for i in range(22)}}
    with pytest.raises(ValueError, match="original forecast archive"):
        experiment.require_archive(tmp_path, trial)


def test_loss_for_every_missing_set():
    # Compare normalized losses directly against both full probability matrices.
    for c in (0, 4, 34):
        prob = (np.ones((8, 8))+2*np.eye(8)+c*(np.arange(8) == 3))/(10+c)
        def information(p):
            a = p[:, None]
            b = p[None, :]
            return np.array([(a*np.log(a/b)).sum(), ((np.sqrt(a)-np.sqrt(b))**2).sum()])
        whole = information(prob)
        costs = [stress.missing_loss(c, name) for name in ("kl", "hellinger")]
        for j in range(1, 256):
            missing = ((j >> np.arange(8)) & 1) == 1
            observed = np.column_stack((prob[:, ~missing], prob[:, missing].sum(1)))
            actual = 1-information(observed)/whole
            target = [table[missing.sum(), int(missing[3])] for table in costs]
            assert np.allclose(target, actual, rtol=0, atol=1e-13)


def test_exact_probe_replay_and_zero_masses():
    w = np.random.default_rng(85013).multinomial(stress.DEN, np.full(8, 1/8), size=63)
    w[:8] = stress.DEN*np.eye(8, dtype=int)
    w[8] = stress.DEN//8
    args = 85013, 1, w
    raw = dict(tickets=w, **stress.trial(*args))
    stress.replay(raw, *args)
    for name in stress.ROUTES:
        corrupt = raw[name].copy()
        corrupt[0, 1] ^= 1
        with pytest.raises(ValueError, match="list replay"):
            stress.replay({**raw, name: corrupt}, *args)
    assert stress.expected(w[0])[2:] == (0, 0, 0)
    assert stress.expected(w[8])[2:] == (1, 1, (40320+20160*56)/8**8)


def test_public_replay_and_independent_body_probe(tmp_path, monkeypatch):
    train.train_seed(tmp_path, 1596, generations=1)
    root = tmp_path/"1596"
    monkeypatch.setattr(audit, "SEEDS", (1596,))
    monkeypatch.setattr(audit, "K", 1)
    audit.run(tmp_path)
    assert audit.first_screen(tmp_path)["odds"] < 30
    assert audit.all_odds(tmp_path, seeds=(1596,), visits=1) < 30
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
    row = load(root/"spread/train_1.json")
    with np.load(root/"spread/examples_1.npz") as file:
        sample = dict(file)
    for key, error in (("batch", "schedule"), ("coin", "suggestion coin"), ("updated", "censored update"),
                       ("anchor_target", "public label"), ("favorite", "favorite"),
                       ("kept", "kept disagrees"), ("cell", "cell disagrees")):
        fake = {**sample, key: sample[key].copy()}
        fake[key].flat[0] ^= 1
        with pytest.raises(ValueError, match=error):
            audit.decisions(fake, row, audit.start())
    after = model.restore(root/"spread/model_1.npz")
    audit.replay(sample, row, before, before, after)
    drift = sample["first_mass"].copy()
    drift[0, 0, 1] += 1e-15
    with pytest.raises(ValueError, match="exact favorite"):
        audit.replay({**sample, "first_mass": drift}, row, before, before, after)
    for key in ("first_mass", "first_w", "first_logits", "digits", "slots", "target", "surface", "body_prior"):
        with pytest.raises(ValueError, match=f"layout {key}"):
            audit.replay({**sample, key: sample[key][:, :1]}, row, before, before, after)
    for key in ("digits", "slots"):
        inactive = {**row, "arm": "gradient", "g": 2}
        with pytest.raises(ValueError, match=f"layout {key}"):
            audit.replay({**sample, key: np.array([])}, inactive, before, before, after)
    for key, error in (("updated", "integer update"), ("target", "normalization"),
                       ("digits", "route coins"), ("slots", "route coins")):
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
    monkeypatch.setattr(evaluate.precision, "FLAGGED", ((1596, "spread", 1),))
    with opening(log, "public test"):
        evaluate.score_seed(tmp_path, out, log, "toy", 1596, ops[:63], lengths[:63], generations=1)
    actual = evaluate.precision.annotate({"numeric_gates": True}, out)
    assert not actual["numeric_gates"] and actual["position_diagnostics"][0]["positions"] == 81900
    rows = load(out/"1596"/"rows.json")
    with np.load(out/"1596"/"initial.npz") as data:
        recount.decode(data, initial=True)
    with np.load(out/"1596"/"spread_1.npz") as data:
        recount.decode(data, initial=False)
    for g in (0, 1):
        law = stress.inputs(out, 1596, g)
        tape = dict(tickets=law, **stress.trial(1596, g, law))
        stress.replay(tape, 1596, g, law)
    assert sum(row.get("refinement_words", 0) for row in rows) == 0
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
    prepare.producer.worker(tmp_path/"out", 1596, probe=True)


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
            scores = audit.tickets(audit.start(), g)
            mass = (scores[np.arange(40), truth]/((1 << 28)*g*g)).tolist()
            other = scores.copy()
            other[np.arange(40), truth] = 0
            gap = scores[np.arange(40), truth]-other.max(1)
            kept = np.zeros(40, int) if arm in ("stranded", "complete", "iid_complete") else b
            cell["projection"] = {"rows": 40, "all": mass, "error": 1e-8, "body_error": 1e-8,
                                  "complete": [0]*40, "kept": kept.tolist(), "passing": b.tolist(),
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
        ordinary = panel(valid, 450, rng("c16-eval-grades", seed))
        extra = panel(truth[:, :, 1:], 450, rng("c16-search", seed))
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
            if arm not in ("spread", "perfect"):
                dest.hardlink_to(folder/"spread_1.npz")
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
    assert result["projection"]["pass"] and result["projection"]["arms"]["spread"]["rows"] == 3840
    gate = comparison.read(design, tmp_path)
    assert not result["transfer"]["pass"] and result["transfer"]["gains"]["spread-same@mass"]["gain"] == 0
    assert len(result["transfer"]["cells"]) == 22
    assert len(result["pressure"]["rows"]) == 7
    assert len(result["pressure"]["rows"][0]["checks"]) == 9
    assert result["pressure"]["grade_decisions"] == 0 and result["pressure"]["groups"] == 2709504
    assert len(result["transfer"]["gains"]) == 6
    assert result["recounted"] == 2128
    assert result["replayed"] == {"panels": 12515328, "votes": 2440488960, "ambiguous_alias_pairs": 0}
    s = design.SEEDS[2]
    j = 0
    target = gate[s, "spread", 6]
    with np.load(tmp_path/str(s)/"spread_6.npz") as f:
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


def test_support_and_gate_accounting():
    from research.llm_rsi.policy import cost
    assert report.diagnostics()["projection_probe"] == 16*13*6*80*cost(1)
    grid = np.array([[8, 1, 1, 1, 1, 1, 1, 1]], np.int64)*8
    masks = np.array([[255, 1, 0]], np.uint8)
    with pytest.raises(ValueError, match="ticket bounds"):
        support.possible("iid", np.full((1, 8), 2**61, np.int64), masks)
    assert support.possible("same", grid, masks).tolist() == [[False, True, False]]
    assert support.possible("spread", grid, masks).tolist() == [[False, False, False]]
    assert support.possible("reveal", grid, masks).tolist() == [[False, True, False]]
    assert support.possible("iid", grid, masks).tolist() == [[True, True, False]]


def test_exact_joint_inversion():
    from fractions import Fraction as Q
    grid = [1, 3, 4, 3, 8, 7, 2, 1]
    high = [.1, .25, .75, .4, .33, .8, .11, .5]
    w = deploy.masses(grid, high)
    for j in range(8):
        assert Q(w[j]+w[j+8], sum(w)) == Q(grid[j], sum(grid))
        assert Q(w[j+8], w[j]+w[j+8]) == Q(high[j])
    tiny = deploy.masses([9661841408]+[262144]*7, [.5]*7+[2.**-40])
    with pytest.raises(ValueError, match="encoding precision"):
        deploy.centers(tiny)
    u = deploy.UNIT
    x = np.array([0, u//3-1, u//3, u//3, u//3+1, u-1])
    class Digits:
        def __init__(self):
            self.words = iter([0, (1 << 64)-1])

        def random_raw(self):
            return next(self.words)

    chosen, words = deploy.invert([1, 2], x, Digits())
    assert words == 2 and chosen.tolist() == [0, 0, 0, 1, 1, 1]
    chosen, words = deploy.invert([1, 1], np.array([u//2-1, u//2]), Digits())
    assert words == 0 and chosen.tolist() == [0, 1]


def test_odds_screen():
    stream = rng("odds-fixture")
    norm = stream.normal(size=32)
    w = stream.normal(size=(16, 32))
    b = stream.normal(size=(64, 8))*4
    bound = audit.odds_screen(w, norm, b)
    x = stream.normal(size=(65536, 32))
    x *= np.sqrt(32)/np.linalg.norm(x, axis=1)[:, None]
    logits = (x*norm)@w.T+np.tile(b, (1024, 2))
    pair = np.logaddexp(logits[:, :8], logits[:, 8:])
    i = pair.argmax(1)
    best = pair.max(1)
    pair[np.arange(len(x)), i] = -np.inf
    assert np.max(best-np.logaddexp.reduce(pair, axis=1)) <= bound
    assert audit.odds_screen(w*0, norm, b*0) == pytest.approx(-np.log(7))


def test_release_key_binding(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from dataclasses import replace
    fake = replace(experiment.study, producer=SimpleNamespace(RESULTS=tmp_path),
                   oracle=SimpleNamespace(COMMITMENT=digest(bytes(32))))
    monkeypatch.setattr(experiment.Study, "verify", lambda self: None)
    release = tmp_path/"ladder_seed.hex"
    release.write_text("00"*32)
    fake.verify()
    release.write_text("01"*32)
    with pytest.raises(ValueError, match="released commitment"):
        fake.verify()


def test_nonheavy_favorite_outside_theorem():
    from itertools import permutations
    # The offsets are tenths of a slot, each has a uniformly random permutation.
    counts = np.array([29, 5, 4, 2])
    mix = [[4, 0, 0, 0]]*4+[[2, 1, 1, 0]]*3+[[2, 1, 0, 1]]*2+[[3, 0, 1, 0]]
    assert np.array_equal(np.sum(mix, axis=0), counts)
    p = (1+20*(np.arange(4) == 1)+2*np.eye(4))/26

    def information(row):
        present = np.asarray(row) > 0
        q = p[:, present]
        if not present.all():
            q = np.column_stack((q, p[:, ~present].sum(1)))
        a, b = q[:, None], q[None, :]
        return np.array([(a*np.log(a/b)).sum(), ((np.sqrt(a)-np.sqrt(b))**2).sum()])

    def order_gain(order):
        ids = np.repeat(np.asarray(order), counts[list(order)])
        return np.mean([information(np.bincount(ids[j::10], minlength=4)) for j in range(10)], axis=0)

    diff = np.mean([information(v) for v in mix], axis=0)-np.max(
        [order_gain(o) for o in permutations(range(4))], axis=0)
    assert np.all(diff > [.013, .0057])
