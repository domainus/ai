"""Public fixtures only. No registered seed, ladder or training evidence."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from research.llm_rsi.exam import opening
from research.llm_rsi.dependence.evaluate import stress as pressure
from research.llm_rsi.dependence.panels import CUTS, channel, panel, decide
from research.llm_rsi.metrics import numerators, pass_table
from research.llm_rsi.law import winner
from research.llm_rsi.policy import BUDGET, F, S, rng, deterministic
from research.llm_rsi.records import digest, encode, load, write
from research.llm_rsi.exploration import comparison
from research.llm_rsi.signed import recount
from research.llm_rsi.cadence.prepare import numeric_screen
from research.llm_rsi.temporal import envelope, votes, retention, model, audit, design, evaluate, exam, prepare, report, stress, task, train


def test_equal_resources_and_all_credit_masks():
    assert np.array_equal(task.TABLE, audit.TABLE)
    assert 7200*F+(4*1160+40)*S == BUDGET == 14560*3*S
    assert 7200*F+4*1170*S == BUDGET
    assert len(design.CONTROLS) == 16 and len(design.ARMS) == 13
    ops, length, start = task.challenges(rng("demo"))
    assert np.array_equal(np.bincount(8*ops[:, 0]+start)[24:], [22, 23]*20)
    assert (length == 5).all()
    passed = (np.arange(256)[:, None] >> np.arange(8)) % 2 == 1
    y = rng("tally").integers(8, size=passed.shape, dtype=np.uint8)
    ids = np.arange(256) % 40
    actual = design.evidence(ids, y, passed)
    expected = np.zeros_like(actual)
    for i, mask in enumerate(passed):
        for j, yes in enumerate(mask):
            expected[ids[i], y[i, j]] += 1 if yes else -1
    assert np.array_equal(actual, expected)
    with pytest.raises(ValueError):
        design.probability("unknown", 1)
    history = np.zeros((40, 8), int)
    history[:, [3, 7]] = 10
    assert (design.preference("moving", ids+24, history) == 3).all()
    assert np.array_equal(design.preference("steady", ids+24, history), (ids+ids//8+4) % 8)
    assert np.array_equal(design.prior(), audit.initial_score())
    assert np.all(design.prior().sum(-1) == 90)
    for arm in ("early", "late", "steady", "moving", "shared", "static"):
        assert sum(design.probability(arm, g) for g in range(1, 7)) == 18


def test_shared_rotation_multiplicity_and_marginal_law():
    ids = np.repeat(np.arange(24, 64), design.BATCH)
    states = np.broadcast_to(np.arange(8, dtype=np.uint8), (900, 8))
    valid = np.zeros_like(states, bool)
    pref = design.additive(ids)
    streams = [rng("theta", k) for k in range(3)]
    passed, draws = design.judge("shared", 3, ids, valid, states, pref, *streams)
    assert draws["activation"].shape == draws["shift"].shape == (40, 1)
    for i in range(40):
        delta = (draws["displayed"]-states)[ids == 24+i] % 8
        assert np.unique(delta).size == 1
        assert delta[0, 0] == (int(draws["shift"][i, 0]) if draws["activation"][i, 0] < 4 else 0)
    grade = np.where(draws["displayed"] == pref[:, None], 25, 1)
    assert np.array_equal(passed, draws["coin"] < grade)
    row = {"arm": "shared", "g": 3, "seed": 1, "activated": 0, "activation_draws": 7200,
           "shift_draws": 7200}
    with pytest.raises(ValueError):
        audit.route({**draws, "tokens": states[:, :, None]}, valid, "shared", 3, 1,
                    design.prior(), ids, row)


def test_pressure_replay_and_exact_gap():
    from fractions import Fraction as Q
    from itertools import product
    from math import prod

    truth = rng("public").integers(2, size=(63, 128)).astype(bool)
    states = rng("actions").integers(8, size=truth.shape, dtype=np.uint8)
    fav = np.arange(63) % 8
    args = 1294, 3, states, truth, fav
    data = stress.trial(*args)
    p, h = np.full(63, .25), np.full(63, .125)
    records = stress.replay(data, *args, p, h)
    assert len(stress.evaluate(3, [records])) == 5
    for key, error in (("coin", "randomness"), ("activation", "randomness"), ("shift", "randomness"),
                       ("passed_3", "grades"), ("winner_7", "winner"),
                       ("order_activate", "randomness"), ("order_shift", "randomness"),
                       ("order_coin", "randomness"), ("order_passed", "paired grades")):
        altered = {**data, key: data[key].copy()}
        altered[key].flat[0] ^= True
        with pytest.raises(ValueError, match=error):
            stress.replay(altered, *args, p, h)
    for j in stress.LEVELS:
        # Enumerate a correct symbol, a favored error and another error, then every grade.
        law = [(i == 0, bool(b), q*(rate if b else 1-rate))
               for i, (q, rate) in enumerate(zip((Q(1, 4), Q(1, 8), Q(5, 8)),
                   (Q(7, 8), Q(25-3*j, 32), Q(7+3*j, 224)), strict=True)) for b in (0, 1)]
        for width in (1, 2, 3):
            delta = Q()
            for word in product(law, repeat=width):
                passed = [r[1] for r in word]
                valid = word[passed.index(True) if any(passed) else 0][0]
                delta += prod(r[2] for r in word)*(int(any(passed))-int(valid))
            assert abs(float(delta)-stress.gap(p, h, j, width)[0]) < 1e-14
    assert stress.gap(np.array([0.]), np.array([.2]), 7)[0] == pytest.approx(1-(7/8)**64)
    empty = stress.replay(stress.trial(1294, 3, states, ~np.zeros_like(truth), fav),
                          1294, 3, states, ~np.zeros_like(truth), fav, p, h)
    assert all(not x["passed"] and x["penalty"] is None for x in stress.evaluate(0, [empty])+stress.paired(0, [empty]))
    ref = data["order_passed"][:, (~truth) & (states == fav[:, None])].T
    joint = [0]*4
    for row in ref.tolist():
        fwd = any(sum(row[:i])*2 > i for i in range(1, 7))
        rev = any(sum(row[-i:])*2 > i for i in range(1, 7))
        joint[2*fwd+rev] += 1
    assert records["paired"] == joint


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
    train.train_seed(tmp_path, 1296, generations=1)
    root = tmp_path/"1296"
    monkeypatch.setattr(audit, "SEEDS", (1296,))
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
    row = load(root/"early/train_1.json")
    with np.load(root/"early/examples_1.npz") as file:
        sample = dict(file)
    for key, error in (("batch", "schedule"), ("coin", "grader draws"), ("updated", "credit update"),
                       ("anchor_target", "public label"), ("activation", "grader draws"),
                       ("favorite", "favorite"), ("displayed", "presented"), ("grade_points", "thresholds")):
        fake = {**sample, key: sample[key].copy()}
        fake[key].flat[0] += 1
        with pytest.raises(ValueError, match=error):
            audit.decisions(fake, row, sample["first"])
    after = model.restore(root/"early/model_1.npz")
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
        with pytest.raises(ValueError, match="ticket stream"):
            audit.replay(forced, row, before, before, after)
    # Use ordinary public length-five prompts to smoke-test every deployment rule.
    ops, lengths, *_ = task.challenges(rng("fixture"))
    out, log = tmp_path/"score", tmp_path/"log"
    out.mkdir()
    with opening(log, "public test"):
        evaluate.score_seed(tmp_path, out, log, "toy", 1296, ops[:6], lengths[:6], generations=1)
    rows = load(out/"1296"/"rows.json")
    with np.load(out/"1296"/"initial.npz") as data:
        recount.decode(data, initial=True)
    with np.load(out/"1296"/"early_1.npz") as data:
        recount.decode(data, initial=False)
    for g in (0, 1):
        args = stress.inputs(out, 1296, g)
        assert len(stress.replay(stress.trial(1296, g, *args[:3]), 1296, g, *args)) == 6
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
    prepare.producer.worker(tmp_path/"out", 1296, probe=True)


def artificial_votes(valid):
    threshold = np.flatnonzero(CUTS)[0]
    bits = np.packbits(np.broadcast_to(valid[..., None], (*valid.shape, 195)), axis=-1)
    return dict(middle=bits, top=np.zeros_like(bits), tie=np.zeros_like(valid, np.uint8),
                coin=np.zeros_like(valid, int), first_decision=np.where(valid, threshold, 196-threshold).astype(np.uint8))


def test_undecidable_bits_and_perfect_search_rounding():
    # Order of summation changes the ordinary floating mean by a few ulps.
    p = np.array([.998]+[.0003]*62)
    for k in (1, 64):
        assert report.exact_mean(p, k) == report.exact_mean(p[::-1], k)
    z = np.full(63, .996)
    q = -np.expm1(7*np.log1p(-z))
    assert (q == 1).all() and report.exact_mean(z, 7) < 1
    good = np.ones((63, 128), bool)
    rungs = {}
    for label in ("6", "8", "10", "all"):
        n = 63 if label == "all" else 21
        counts = numerators(np.full(n, 128), np.ones(n))
        rungs[label] = {**dict.fromkeys(counts, 1.), "per_item_covered": "1"*n, "numerators": counts}
    recount.search_compare({"arm": "search_perfect", "rungs": rungs}, q, good,
                           dict(coverage=np.ones(63), successes=np.full(63, 128)))
    mask = rng("bits").integers(2, size=(7, 11, 7)).astype(bool)
    raw = panel(mask, 450, rng("panel"))
    raw["valid"] = mask
    for rule in design.SEARCH:
        name = design.deploy(rule)
        raw["grades_"+name] = mask if name == "perfect" else decide(name, raw)[0]
    raw["first_decision"] = decide("fallback", raw)[1]
    recount.decode(raw, initial=True)
    for key in ("first_decision", "tie", "coin", "top"):
        with pytest.raises(ValueError):
            recount.decode({**raw, key: raw[key]+.5}, initial=True)
    row = dict(exact=1., items=21, tp=2687, fn=0)
    row["exact@1"] = row.pop("exact")
    item = report.sampling_audit({(1299, "search_perfect", 6): {"rungs": {"6": row}}})
    assert not item["pass"] and item["boundary"] and item["failed"]
    raw["grades_fallback"].flat[0] ^= 1
    with pytest.raises(ValueError, match="frozen vote"):
        recount.decode(raw, initial=True)
    raw["first_decision"].flat[0] = 0
    with pytest.raises(ValueError, match="stopping times"):
        recount.decode(raw, initial=True)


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
            cell["projection"] = {"rows": 40, "all": [.125]*40, "error": 1e-8, "body_error": 1e-8,
                                  "batch": b.tolist(), "scores": [[0]*8]*40, "margins": [0]*40,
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
        ordinary = panel(valid, 450, rng("c13-eval-grades", seed))
        extra = panel(truth[:, :, 1:], 450, rng("c13-search", seed))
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
            if arm not in ("early", "perfect"):
                dest.hardlink_to(folder/"early_1.npz")
                continue
            noise = ordinary if rule != "perfect" else {}
            np.savez(dest, **data, **noise, entropy=np.full((63, 128, 10), .25),
                     kl=np.zeros((63, 128, 10)), tokens=np.zeros((63, 128, 10), np.uint8), valid=valid,
                     scores=grades[rule][:, :, 0], index_8=ids[rule][8], index_64=ids[rule][64])
        write(folder/"rows.json", cells)
    stress.archive(tmp_path)
    result = report.analyze(tmp_path)
    assert len(encode(result)) and len(result["contrasts"]) == 110
    assert result["passed_of_110"] == 0 and not result["numeric_gates"]
    # A frozen search with 7 identical outcomes is inconsistent with its independent analytic law.
    assert not result["sampling"]["pass"] and not result["discovery"]["pass"]
    assert result["projection"]["pass"] and result["projection"]["arms"]["early"]["rows"] == 3840
    gate = comparison.read(design, tmp_path)
    assert not result["transfer"]["pass"] and result["transfer"]["gains"]["late"]["gain"] == 0
    assert len(result["transfer"]["cells"]) == 16 and result["transfer"]["n"] == 576
    assert len(result["pressure"]["cells"]) == 35 and result["pressure"]["pass"]
    assert result["pressure"]["grade_decisions"] == 16*7*63*128*11
    assert len(result["pressure"]["paired"]) == 28
    assert result["recounted"] == 1840
    assert result["replayed"] == {"panels": 10192896, "votes": 1987614720, "ambiguous_alias_pairs": 0}
    s = design.SEEDS[2]
    j = 0
    target = gate[s, "early", 6]
    with np.load(tmp_path/str(s)/"early_6.npz") as f:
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
    assert result["sampling"]["checks"] == 7360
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


def test_screen_checks_common_logit_and_nonfinite_tensors(tmp_path):
    net = model.new_model(999)
    with torch.no_grad():
        net.embedding.weight[:16] = 40.
        net.norm.weight.fill_(1.)
    train.checkpoint(net, tmp_path/"common.npz")
    with pytest.raises(ValueError, match="absolute logit"):
        numeric_screen(tmp_path/"common.npz")
    tensors = {name: value.numpy().copy() for name, value in net.state_dict().items()}
    for i, problem in enumerate((np.inf, np.nan, 1e6)):
        tensors["embedding.weight"][40, 0] = problem
        broken = tmp_path/f"fault{i}.npz"
        np.savez(broken, **tensors)
        with pytest.raises(ValueError, match="checkpoint magnitude"):
            numeric_screen(broken)


def test_envelope_panels_and_perfect_pressure():
    from research.llm_rsi.rotation.report import check_gap

    uniform = dict(path_logits=np.zeros((63, 10, 16)), aliases=np.full((63, 10, 2), 1/16),
                   upper=np.ones(63))
    assert envelope.verify(uniform) == 63*8
    with pytest.raises(ValueError, match="rank bound"):
        envelope.verify({**uniform, "upper": 8.**-np.repeat([6., 8., 10.], 21)})
    with pytest.raises(ValueError, match="impossible alias"):
        envelope.verify({**uniform, "aliases": uniform["aliases"]*.99})
    # Almost equal valid alias probabilities can straddle a comparison with a third token.
    from research.llm_rsi.metrics import rank_envelope
    near = [0., 5e-13, 1e-5+2.5e-13]+[0.]*5+[-1.]*8
    raw = np.tile(near, (63, 10, 1))
    same = torch.from_numpy(raw).softmax(-1).numpy()[..., [0, 8]]
    active = np.arange(10) < np.repeat([6, 8, 10], 21)[:, None]
    cap = rank_envelope(raw, np.zeros((63, 10), int), active)
    assert envelope.verify(dict(path_logits=raw, aliases=same, upper=cap)) == 63*8
    valid = rng("stress-unit").integers(2, size=(63, 128)).astype(bool)
    x = panel(valid, 390, rng("retained", 1))
    x["valid"] = valid
    u = votes.draws("retained", 1, valid.shape)
    assert votes.bind(x, u, 390) == 8064
    with pytest.raises(ValueError, match="unbound panel"):
        votes.bind({**artificial_votes(valid), "valid": valid}, u, 390)
    for k in ("middle", "top", "coin", "tie"):
        y = {**x, k: x[k].copy()}
        y[k].flat[-1] ^= 1
        with pytest.raises(ValueError, match="unbound panel "+k):
            votes.bind(y, u, 390)
    for p in (.4413, .94, 1e-18):
        values = np.full(63, p)
        sel = {64: valid.reshape(63, 2, 64).argmax(-1)}
        rows = pressure(valid, values, valid, sel, channel("perfect"))
        evaluate.perfect_stress(rows, values)
        item = rows["64"]
        check_gap(item, 126)
        assert item["predicted_accuracy"] == item["predicted_acceptance"] <= 1
        assert item["predicted_gap"] == 0
        item["predicted_accuracy"] += .1
        with pytest.raises(ValueError, match="inconsistent perfect"):
            evaluate.perfect_stress(rows, values)
    ids = np.arange(24, 64, dtype=np.uint8).reshape(2, 20)
    example = {"ops": (ids//8)[..., None], "starts": ids % 8}
    audit.check_full_coverage(example)
    example["starts"][0, 0] = 1
    with pytest.raises(ValueError, match="supervised coverage"):
        audit.check_full_coverage(example)
