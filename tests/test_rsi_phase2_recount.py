"""End-to-end decision replay on invented count tables. No prompts or oracle calls."""

from fractions import Fraction as F
from hashlib import sha256
import json

import numpy as np
import pytest

from research.llm_rsi.phase2 import (dryrun, extract, gates, measure, overview, pressure, protocol as p, recount,
                                     release, retry, runtime, scored, sensitivity, views)


def fixture(work=None):
    rng = np.random.default_rng(902)
    logits = rng.standard_normal((96, 128, 3, 4)).astype(np.float32)
    coin = rng.integers(3, size=(96, 128), dtype=np.int8)
    y = rng.integers(4, size=(96, 128), dtype=np.uint8)
    y[0] = 3
    prob = views.probabilities(logits)
    valid = y == 0
    report, counts = pressure.conditions(logits, logits, coin, y)
    ranks = dict.fromkeys(extract.RANKS, 3.)
    c = valid.sum(1)
    cell = dict(arity=np.repeat(p.CELLS, p.PER_CELL), valid=valid, solutions=c,
                greedy=valid[:, 0], covered=c >= 2, unique=c,
                changed_pairs=c*(c-1), valid_pairs=c*(c-1),
                entropy=np.ones(96), kl=np.zeros(96), ranks=ranks,
                guards=measure.safety_curve(valid, pressure.guard(prob, coin)))
    raw = retry.attempts(valid, valid[:, 0])
    rates = {key: raw for key in extract.CELLS}
    rates.update({f"{a}/5": {k: retry.retry(128, np.zeros(1, int), 1) for k in p.PASS}
                  for a in p.DEPLOYMENTS})
    curves = {key: measure.safety_curve(valid, pressure.guard(prob, coin, int(key[-2:])/100))
              for key in ("native50", "native70", "rotated70")}
    rates["pressure"] = pressure.registered(valid, prob, curves)
    safety = {g: measure.screens(cell, cell, cell, g) for g in p.HISTORY}
    teach = {g: (2, 3) for g in p.HISTORY}
    verdict = gates.decide(dict.fromkeys(p.RUNS, rates), dict.fromkeys(p.RUNS, safety),
                           dict.fromkeys(p.RUNS, teach), extract.RANKS)
    def broadcast(x, axis=True):
        return np.broadcast_to(x, ((16, 46) if axis else (16,))+x.shape)
    t = {k: broadcast(cell[k]) for k in ("solutions", "unique", "valid_pairs", "changed_pairs",
                                         "greedy", "entropy", "kl")}
    for field in ("atoms", "admitted", "first_atoms", "first_admitted"):
        t[field] = broadcast(np.stack([counts[f"{view}_{field}"] for view in extract.VIEWS]))
    if work is not None:
        # Exercise the actual archive boundary before the public GPU rehearsal.
        detail, orders = {}, {}
        evidence = {"initial/rank_score": prob.mean(2)}
        folder = work/"recheck"
        folder.mkdir()
        labels = work/f"reference/{dryrun.STREAM}"
        labels.mkdir(parents=True)
        for j, name in enumerate(extract.CELLS):
            detail[name] = dict(pressure=report, ranks=ranks)
            orders[name] = [None]*96
            for key in (*t.keys(), "valid"):
                if key in cell:
                    evidence[f"{name}/{key}"] = cell[key]
            evidence[f"{name}/mixture_delta"] = np.zeros(96)
            evidence.update({f"{name}/{k}": v for k, v in counts.items()
                             if k.endswith(("atoms", "admitted"))})
            extra = np.full((96, 0 if j else 1280), 3, dtype=np.uint8)
            runtime.save(labels/(name.replace("/", "_")+".npz"), labels=np.c_[y, extra, y[:, 0]])
        runtime.write(folder/"rates.json", scored.serialize(rates))
        runtime.write(folder/"checks.json", scored.serialize(safety))
        runtime.write(folder/"order.json", orders)
        runtime.write(folder/"detail.json", detail)
        runtime.save(folder/"per_prompt.npz", **evidence)
        runtime.save(folder/"services.npz", **{f"g{g}_k{k}": np.zeros((32, 5, 96), np.uint16)
                                               for g in p.HISTORY for k in p.K})
        runtime.write(work/"difficulty.json", [dict(row=j, arity=int(n), depth=3, programs=400,
                                                   solutions=1) for j, n in enumerate(cell["arity"])])
    training = np.stack([extract.teacher(dryrun.empty_teaching())]*16)
    for g in range(5):
        j = 1 if g > 2 else 2
        training[:, 0, g, (0, 3, j, 3+5*j), 2:] = [9, 4, 3, 2, 1, 3]
    raw = np.zeros((*training.shape[:-1], 4), dtype=np.uint16)
    raw[..., 2] = training[..., 2]
    raw[..., 3] = training[..., 1]-training[..., 2]
    verdict["sensitivity"] = dict(noise=sensitivity.noise(dict.fromkeys(p.RUNS, rates)),
                                  masked={}, seeds=sensitivity.seeds(dict.fromkeys(p.RUNS, safety),
                                                                    dict.fromkeys(p.RUNS, teach),
                                                                    extract.RANKS))
    t.update(task_arity=cell["arity"], initial_score=broadcast(prob.mean(2), False),
             packed=broadcast(np.packbits(valid, axis=-1)),
             initial_valid=broadcast(valid, False), rank=broadcast(np.array(list(ranks.values()))),
             service=np.zeros((16, 5, 4, 32, 5, 96), np.uint16), training=training, training_guard=raw)
    return t, json.loads(json.dumps(extract.schema())), json.loads(json.dumps(verdict))


def test_full_size_development_release_layout_from_invented_data(tmp_path):
    from research.llm_rsi.phase2 import coupling
    t, _, verdict = fixture(tmp_path)
    receipt = dryrun.package(tmp_path)
    assert len(receipt) == 64 and int(receipt, 16) > 0
    assert set(x.name for x in tmp_path.iterdir()) == {"recheck", "reference", "difficulty.json"}
    sample = extract.seed_arrays(tmp_path/"recheck", dryrun.empty_teaching())
    tables = extract.combine([sample]*16, json.loads((tmp_path/"difficulty.json").read_bytes()))
    for name in t:
        tables[name] = t[name]
    raw = json.dumps(verdict).encode()
    release.emit(tmp_path/"output", dict(decisions=sha256(raw).hexdigest()), tables, raw)
    summary = overview.summarize(tmp_path/"output")
    json.dumps(summary, allow_nan=False)
    assert summary["models"]["order_prediction"] == "UNRESOLVED"
    assert len(summary["models"]["sparser_rows"]) == 48
    early = summary["models"]["rows"]["early/5"]
    assert early["coverage"] == (t["solutions"][:, 5] >= 2).mean()
    assert early["initial"]["lost"] == early["previous"]["gained"] == 0
    assert early["weight"]["minimum_ratio"] == early["activation"]["minimum_ratio"] == 1
    assert summary["search"]["5/pass1"]["width"] == 641
    assert summary["search"]["5/pass64"]["width"] == 11
    a = summary["pressure"]["initial"]["native50"]
    assert a["tp"]+a["fp"]+a["tn"]+a["fn"] == 96*16*128
    assert a["wrong"]["n"] == a["fp"]+a["tn"]
    assert summary["teaching"]["early/5"]["all"]["precision"] == 2/3
    assert summary["teaching"]["early/5"]["hot"]["precision"] is None
    diagnostic = coupling.read_table(tmp_path/"output")
    assert diagnostic["source"] == summary["source"] and len(diagnostic["checks"]) == 16
    wide = diagnostic["reports"]["initial"]["mean"][64]
    assert wide["native50"]["W_fixed_coin"] == pytest.approx(a["curve"][-1][2])
    assert sum(wide["reduction"].values()) == pytest.approx(wide["native50"]["W"]-wide["rotated70"]["W"])
    assert wide["reduction"]["presentation"] == 0
    json.dumps(diagnostic, sort_keys=True, allow_nan=False)


def test_external_table_recount_and_changed_verdict():
    t, schema, verdict = fixture()
    summary = recount.recount(t, schema, verdict)
    assert summary["tests"] == 79 and not summary["C"]
    assert summary["guards"] == 279 and summary["growth"] == 0
    verdict["holm"]["C/step1/pass4"]["raw"] = 0.
    with pytest.raises(ValueError, match="step1/pass4"):
        recount.recount(t, schema, verdict)
    t["packed"] = t["packed"].copy()
    t["packed"][15, 1, 3, 0] ^= 1
    with pytest.raises(ValueError, match="draw count"):
        recount.layouts(t, schema)


def test_order_clipping_and_exact_unavailable_status():
    sample = dict(distinct=2, mass=[1, 5], cost=[2, 8], lower="1/100000", upper="1/50000")
    figures, flags = extract.ordered([None, sample, dict(sample, lower="1/60000")])
    assert figures.shape == (3, 7)
    assert flags.tolist() == [[False]*4, [True, True, False, True], [True]*4]


def test_count_package_replays_and_fails_closed_on_edit(tmp_path):
    t, _, verdict = fixture()
    raw = json.dumps(verdict).encode()
    source = dict(decisions=sha256(raw).hexdigest())
    first = release.emit(tmp_path/"main", source, t, raw)
    second = release.emit(tmp_path/"check", source, t, raw)
    assert first == second
    with (tmp_path/"main/tables.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="digest"):
        recount.verify(tmp_path/"main")


def test_release_authenticates_stream_even_after_retirement(monkeypatch):
    models = {str(i): dict(training="t", spectra="s", audit="a") for i in p.RUNS}
    raw = "".join(f"receipt {which} inference {i} {str(i)*16} 1000\n"
                  for i in p.RUNS for which in ("primary", "repeat")).encode()
    captured = {str(i): str(i)*16 for i in p.RUNS}
    qualified = dict.fromkeys(models, "p")
    data = {"accept": dict(**captured, transport=sha256(raw).hexdigest(), public=qualified),
            "issue": dict(teaching=qualified), "construct": dict(prompts="x"),
            "difficulty": dict(difficulty="d"), "analyze/family": dict(decisions="z")}
    data.update({f"analyze/{s}": {"archive": s} for s in models})
    monkeypatch.setattr(release, "committed", lambda _: raw)
    monkeypatch.setattr(release, "sha", lambda _: "lock")
    args = ({"seeds": models}, data, "head")
    assert release.source_record(*args)["seeds"]["3102"]["analysis"] == "3102"
    data["accept"]["3102"] = "other"
    with pytest.raises(ValueError, match="transport changed"):
        release.source_record(*args)
    monkeypatch.setattr(release, "committed", lambda _: b"")
    with pytest.raises(ValueError, match="transport digest"):
        release.source_record(*args)


@pytest.mark.parametrize("hits,bad", [(20, 81), (24, 65)])
def test_exact_zero_lift_cannot_support_a_positive_claim(hits, bad):
    # Fifteen small positive changes and a single exactly compensating loss.
    effects = []
    for adverse in (False, True):
        valid = np.zeros((96, 128), bool)
        valid[:bad, :hits] = True
        valid[-3:] = True
        yes = np.zeros_like(valid)
        yes[-3:] = True
        if adverse:
            yes[:bad, hits] = True
        else:
            yes[0, 0] = True
        curve = measure.safety_curve(valid, yes)
        prob = np.repeat(yes[:, :, None].astype(float), 3, axis=2)
        effect = pressure.registered(valid, prob, dict.fromkeys(("native50", "native70", "rotated70"), curve))
        lift = effect["lift"]
        assert isinstance(lift, F)
        a = np.stack(((valid & yes).sum(1), (~valid & yes).sum(1),
                      np.zeros(96, int), np.zeros(96, int)), axis=1)
        exact = recount.finite_guard(valid.sum(1), a, 64)[1]
        assert exact-F(int(valid.sum()), valid.size) == lift
        effects.append(lift)
    assert effects[0] > 0 and gates.average([effects[0]]*15+[effects[1]]) == 0


def test_constant_margin_and_bad_evidence_are_detected():
    atoms = np.zeros((96, 4, 8), np.int64)
    atoms[:, 1, [1, 3, 5, 7]] = [1, 1, 3, 1]
    assert recount.dependence(atoms)[0] is None
    t, schema, _ = fixture()
    for key, bad in (("greedy", np.ones((16, 46), bool)),
                     ("admitted", np.full_like(t["admitted"], 128))):
        with pytest.raises(ValueError):
            recount.layouts({**t, key: bad}, schema)
    t["training"][0, 0, 0, 0, 6] = 0
    with pytest.raises(ValueError, match="teaching counts"):
        recount.layouts(t, schema)


def test_scalar_label_order_checked_even_when_every_count_matches(tmp_path):
    seed = dryrun.STREAM
    path = tmp_path/str(seed)
    path.mkdir()
    data = {"packed": np.zeros((1, 46, 96, 16), np.uint8),
            "greedy": np.zeros((1, 46, 96), bool)}
    for j, cell in enumerate(extract.CELLS):
        labels = np.full((96, 1409 if j == 0 else 129), 3, dtype=np.uint8)
        labels[0, 0] = 0
        labels[1, -1] = 0
        np.savez(path/(cell.replace("/", "_")+".npz"), labels=labels)
    data["packed"][0, :, 0, 0] = 128
    data["greedy"][0, :, 1] = True
    release.pairing(tmp_path, data, (seed,))
    data["packed"][0, 5, 0, 0] = 64
    with pytest.raises(ValueError, match="draw order early/5"):
        release.pairing(tmp_path, data, (seed,))


def test_timing_counts_require_correct_visit_and_direction():
    table = np.stack([extract.teacher(dryrun.empty_teaching())]*16)
    recount.teachers(table)
    table[0, 1] = table[0, 0]
    with pytest.raises(ValueError, match="teaching schedule"):
        recount.teachers(table)


def test_independently_rounded_noise_limits_agree_exactly():
    for count in (2, 8, 32, 128):
        assert gates.radius(count) == recount.noise_radius(count)
