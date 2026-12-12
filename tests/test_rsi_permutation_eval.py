"""Public fixtures only. No registered seed, ladder or training evidence."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from research.llm_rsi.exam import opening
from research.llm_rsi.policy import BUDGET, F, S, rng, deterministic
from research.llm_rsi.records import digest, load
from research.llm_rsi.signed import recount
from research.llm_rsi.cadence.prepare import numeric_screen
from research.llm_rsi.cadence import model
from research.llm_rsi.permutation import audit, design, evaluate, exam, experiment, family, prepare
from research.llm_rsi.permutation import report, stress, task, train


@pytest.fixture
def toy(monkeypatch):
    """The dummy key is used only with synthetic operator digests and swap targets."""
    table = np.empty((8, 8), np.uint8)
    for j in range(8):
        table[j] = (np.arange(8)+j+1) % 8 if j < 3 else np.arange(8)
    public = table.copy()
    public[3:, 0] = 255
    for module in (family, task, audit, evaluate, report):
        monkeypatch.setattr(module, "TABLE", public)

    class Synthetic:
        def hexdigest(self):
            return "1"  # Leave column 0 unused throughout the public draws.

    monkeypatch.setattr(exam, "sha256", lambda _: Synthetic())
    return table


def test_resources_and_unexposed_rows():
    assert np.array_equal(task.TABLE, audit.TABLE) and (task.TABLE[3:, 0] == 255).all()
    assert 7200*F+(4*1160+40)*S == BUDGET == 14560*3*S
    assert 7200*F+4*1170*S == BUDGET
    ops, length, start = task.challenges(rng("demo"))
    assert np.array_equal(np.bincount(8*ops[:, 0]+start)[24:], np.tile(design.BATCH, 5))
    assert (length == 5).all() and (start != 0).all()
    with pytest.raises(ValueError, match="outside visible"):
        family.labels(np.array([3]), np.array([0]))
    assert len(set(design.CONTROLS)) == 23 and "shield" not in design.CONTROLS
    stage = {Path(x).name for x in prepare.STAGE}
    names = {"forecast.py", "forecast.json", "exam.py", "evaluate.py", "stress.py", "recount.py", "report.py"}
    assert not (names & stage)


def test_missing_archive(tmp_path):
    trial = {"files": {str(i): "bad" for i in range(13)}}
    with pytest.raises(ValueError, match="original forecast archive"):
        experiment.require_archive(tmp_path, trial)


def test_public_replay_and_independent_body_probe(tmp_path, monkeypatch, toy):
    train.train_seed(tmp_path, 89102, generations=1)
    root = tmp_path/"89102"
    monkeypatch.setattr(audit, "SEEDS", (89102,))
    monkeypatch.setattr(audit, "K", 1)
    audit.run(tmp_path)
    calls, original = [], audit.alias_screen

    def track(data, calibrated):
        calls.append(calibrated)
        return original(data, calibrated)

    monkeypatch.setattr(audit, "alias_screen", track)
    assert audit.first_screen(tmp_path)["odds"] < 30
    assert calls == [False] + [a in design.CALIBRATED for a in design.ARMS]
    assert audit.all_odds(tmp_path, seeds=(89102,), visits=1) < 30
    before = model.restore(root/"initial.npz")
    with np.load(root/"full_sft/examples_1.npz") as data:
        stats = load(root/"full_sft/train_1.json")
        with pytest.raises(ValueError, match="optimizer checkpoint"):
            deterministic(audit.refit)(dict(data), stats, before, before)
    for arm in design.ARMS:
        path = root/arm/"model_1.npz"
        row = load(root/arm/"train_1.json")
        prepare.validate_work(row, 450)
        span, odds, low = numeric_screen(path, arm in design.CALIBRATED)
        assert span < 55 and odds < 30
        after = model.restore(path)
        if arm == "matching_sft":
            assert low == .5 and not after.offset.any()
            assert np.array_equal(after.first.numpy()[24:].argmax(1), np.tile(np.arange(8), 5))
            continue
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
    row = load(root/"shield/train_1.json")
    with np.load(root/"shield/examples_1.npz") as file:
        sample = dict(file)
    for key, error in (("batch", "schedule"), ("taught_idx", "selection"), ("coin", "suggestion coin"), ("updated", "censored update"),
                       ("anchor_target", "public label"), ("favorite", "favorite"),
                       ("kept", "kept disagrees"), ("cell", "cell disagrees")):
        fake = {**sample, key: sample[key].copy()}
        fake[key].flat[0] ^= 1
        with pytest.raises(ValueError, match=error):
            audit.decisions(fake, row, audit.start())
    after = model.restore(root/"shield/model_1.npz")
    _, law = audit.decisions(sample, row, audit.start())
    audit.replay(sample, row, before, before, after, law)
    drift = sample["first_mass"].copy()
    drift[0, 0, 1] += 1e-15
    with pytest.raises(ValueError, match="exact favorite"):
        audit.replay({**sample, "first_mass": drift}, row, before, before, after, law)
    for key in ("first_mass", "first_w", "first_logits", "digits", "slots", "target", "surface", "body_prior"):
        with pytest.raises(ValueError, match=f"layout {key}"):
            audit.replay({**sample, key: sample[key][:, :1]}, row, before, before, after, law)
    for key in ("digits", "slots"):
        inactive = {**row, "arm": "gradient", "g": 2}
        with pytest.raises(ValueError, match=f"layout {key}"):
            audit.replay({**sample, key: np.array([])}, inactive, before, before, after, law)
    for key, error in (("updated", "integer update"), ("target", "normalization"),
                       ("digits", "route coins"), ("slots", "route coins")):
        fake = {**sample, key: sample[key].copy()}
        fake[key].flat[0] += 1
        with pytest.raises(ValueError, match=error):
            audit.replay(fake, row, before, before, after, law)
    fake = {**sample, "tokens": sample["tokens"].copy()}
    fake["tokens"][..., 1:] = 0
    with pytest.raises(ValueError, match="continuation action"):
        audit.replay(fake, row, before, before, after, law)
    fake = {**sample, "entropy": sample["entropy"].copy()}
    fake["entropy"][88, 7, 9] += 1
    with pytest.raises(ValueError, match="prefix 9 entropy"):
        audit.replay(fake, row, before, before, after, law)
    monkeypatch.setattr(stress, "K", 1)
    # Use only artificial operators. The fixture never builds real test labels.
    ops, lengths, *_ = task.challenges(rng("fixture"))
    out, log = tmp_path/"score", tmp_path/"log"
    out.mkdir()
    with opening(log, "artificial simulation"):
        evaluate.score_seed(tmp_path, out, log, "toy", 89102, ops[:63], lengths[:63], generations=1)
    rows = load(out/"89102"/"rows.json")
    with np.load(out/"89102"/"initial.npz") as data:
        recount.decode(data, initial=True)
    with np.load(out/"89102"/"shield_1.npz") as data:
        recount.decode(data, initial=False)
    with np.load(out/"89102"/"omission.npz") as data:
        assert stress.verify(data, root).shape == (5, 2, 1, 900)
        with pytest.raises(ValueError, match="swap layout"):
            stress.verify({**data, "starts": np.tile(data["starts"], (2, 1, 1))}, root)
        bad = dict(data)
        bad["realized"][0, 0, 1] += .01
        with pytest.raises(ValueError, match="swap ratio"):
            stress.verify(bad, root)
        for name in ("operators", "starts", "favorite", "suggestion"):
            changed = dict(data)
            changed[name][0, 0, 1] ^= 1
            with pytest.raises(ValueError, match="swap"):
                stress.verify(changed, root)
        changed = dict(data)
        for name in ("target", "swapped"):
            changed[name] = changed[name].astype(int)-8
        with pytest.raises(ValueError, match="swap labels"):
            stress.verify(changed, root)
    assert all(row.get("refinement_words", 0) >= 0 for row in rows)
    assert sum("projection" in row for row in rows) == len(design.PROJECTED)
    assert len(rows) == 1+6*len(design.SEARCH)+len(design.ARMS)
    assert all(r["projection"]["error"] < 1e-5 for r in rows if "projection" in r)


def test_ladder_fixture_and_independent_semantics(tmp_path, monkeypatch, toy):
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
            current = toy[j, current]
            seq[:, t] = current
        samples = np.stack((seq, seq+8, seq.copy()), axis=1)
        samples[:, 2, 4] ^= 1
        identity = {"fixture": True}

        def local(*args):
            last = json.loads(log.read_bytes().splitlines()[-1])
            assert last["event"] == "score" and last["phases"] == ["deployment", "reference"]
            assert last["tokens_hash"] == digest(samples.tobytes())
            return evaluate.valid_programs(*args)

        gate = exam.Batch(log, identity, local)
        with pytest.raises(ValueError, match="unregistered"):
            with gate.reference(log, identity, ops, lengths, samples):
                pass
        result = gate.deploy(ops, lengths, samples)
        with pytest.raises(ValueError, match="duplicate"):
            gate.deploy(ops, lengths, samples)
        with pytest.raises(ValueError, match="unregistered"):
            with gate.reference(log, identity, ops, lengths, samples ^ 1):
                pass
        for copy in (samples.reshape(63, -1), samples.view(np.int8)):
            assert copy.tobytes() == samples.tobytes()
            with pytest.raises(ValueError, match="unregistered"):
                with gate.reference(log, identity, ops, lengths, copy):
                    pass
        with gate.reference(log, identity, ops, lengths, samples) as (_, valid):
            assert np.array_equal(valid, result)
            assert (valid == [True, True, False]).all()
        with pytest.raises(ValueError, match="unregistered"):
            with gate.reference(log, identity, ops, lengths, samples):
                pass
    for block, length in enumerate((6, 8, 10)):
        rows = ops[21*block:21*block+21]
        assert len(np.unique(rows, axis=0)) == 21 and (rows[:, 0] >= 3).all()
        assert ((rows[:20] > 2).sum(-1) == length//2-1).all()
        assert sorted(rows[20, rows[20] > 2].tolist()) == list(range(3, 8))


@pytest.mark.skipif(sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists(),
                    reason="canonical macOS process sandbox")
def test_staging(tmp_path):
    prepare.producer.worker(tmp_path/"out", 89102, probe=True)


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


def test_recheck_frozen_numeric_fields(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from dataclasses import replace

    p = SimpleNamespace(RESULTS=tmp_path, TRAINING=tmp_path)
    fake = replace(experiment.study, producer=p)
    monkeypatch.setattr(experiment.Study, "check_freeze", lambda self: None)
    monkeypatch.setattr(audit, "first_screen", lambda _: {"span": 14., "odds": 6.})
    monkeypatch.setattr(audit, "all_odds", lambda _: 26.)
    record = {"replayed": {"fixture": {"pair_log_odds": 33., "logit_range_bound": 51.}}}
    (tmp_path/"training.json").write_text(json.dumps(record))
    expected = experiment.screen(p.TRAINING, record)
    path = tmp_path/"freeze.json"
    path.write_text(json.dumps(expected))
    fake.check_freeze()
    for name in expected:
        path.write_text(json.dumps({k: v for k, v in expected.items() if k != name}))
        with pytest.raises(ValueError, match="changed numerical"):
            fake.check_freeze()
    path.write_text(json.dumps(dict(expected, pair_log_odds=25.)))
    with pytest.raises(ValueError, match="changed numerical"):
        fake.check_freeze()
    monkeypatch.setattr(audit, "all_odds", lambda _: 30.)
    with pytest.raises(ValueError, match="numerical risk"):
        fake.check_freeze()


def test_report_separates_teaching_from_likelihood(monkeypatch):
    def base(design, bank, arm):
        stats = {"training_selection": .8}
        if arm != "perfect":
            stats["training_retained"] = .5
        return [{}, stats]

    monkeypatch.setattr(report.comparison, "trajectory", base)
    monkeypatch.setattr(report, "SEEDS", (1,))
    for arm in ("gradient", "perfect"):
        kept = 0 if arm == "gradient" else 900
        sample = {"learned": 450, "retained": kept, "selected": {"tp": 300, "fp": 150},
                  "taught_valid": 340}
        point = report.trajectory(arm, {(1, arm, 1): {"training": sample}})[1]
        assert "training_retained" not in point
        assert point["training_taught"] == .5 and point["training_evidence"] == kept/900


def test_score_checks_workspace_before_opening(tmp_path, monkeypatch):
    def forbidden(self):
        pytest.fail("started scoring")

    monkeypatch.setattr(experiment.Study, "score", forbidden)
    monkeypatch.delenv("TMPDIR")
    with pytest.raises(ValueError, match="private TMPDIR"):
        experiment.study.score()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    (tmp_path/"rescore").mkdir()
    with pytest.raises(ValueError, match="rescore destination"):
        experiment.study.score()


def test_retired_replay_does_not_need_original_training(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from dataclasses import replace
    from research.llm_rsi.records import encode, sha, write

    def train_all(path):
        path.mkdir()
        (path/"artifact").write_bytes(b"fixture")
        return {"mock": True}

    def evaluate(self, path, folder, log, replica, ops, lengths):
        assert path == folder.parent/"fresh" and replica == "replay"
        folder.mkdir()
        return "match"

    def analyze(folder, *, training):
        assert training == folder.parent/"fresh" and (training/"artifact").is_file()
        return {"mock": True}

    ops, lengths = np.arange(4), np.arange(2)
    prompt_hash = digest(ops.tobytes()+lengths.tobytes())
    journal = tmp_path/"archive"
    journal.write_bytes(b"archived")
    p = SimpleNamespace(RESULTS=tmp_path, RUN=tmp_path/"logs", config=lambda: {}, train_all=train_all,
                        ACCESS=journal)
    oracle = SimpleNamespace(ladder=lambda path, log: (ops, lengths))

    def check_log(self, binding, record, prompts, folder):
        assert prompts == prompt_hash and folder.is_dir()
        return 9

    monkeypatch.setattr(experiment.PermutationStudy, "check_access", check_log)
    fake = replace(experiment.study, producer=p, oracle=oracle, analyze=analyze)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(experiment.Study, "check_freeze", lambda self: None)
    monkeypatch.setattr(experiment.Study, "evaluate", evaluate)
    seen = []
    monkeypatch.setattr(experiment, "screen", lambda path, _: seen.append(path) or {"mock": True})
    for name in ("summary", "freeze"):
        write(tmp_path/f"{name}.json", {"mock": True})
    release = tmp_path/"ladder_seed.hex"
    release.write_text("ff"*32)
    write(tmp_path/"training.json", {"config": {}, "config_sha256": digest(encode({})), "replayed": {"mock": True},
                                     "files": {"artifact": digest(b"fixture")}})
    write(tmp_path/"receipt.json", {"binding": {"freeze": sha(tmp_path/"freeze.json")},
                                    "summary": sha(tmp_path/"summary.json"), "replay_key_file": sha(release),
                                    "files": {}, "prompt_hash": prompt_hash, "access": sha(journal), "batches": 9,
                                    "evaluation": "match", "recheck": "match"})
    fake.replay()
    fake.replay()
    assert len(set(seen)) == 2 and all(path.name == "fresh" and not path.exists() for path in seen)
    assert len(list((p.RUN/"replays").glob("*.jsonl"))) == 2
    journal.write_bytes(b"altered")
    with pytest.raises(ValueError, match="changed retired evidence"):
        fake.replay()


@pytest.mark.parametrize("x", [-1, 8, 1.5, False])
def test_bad_swap_label(x):
    with pytest.raises(ValueError, match="swap labels"):
        stress.check_labels(np.array([x]))
