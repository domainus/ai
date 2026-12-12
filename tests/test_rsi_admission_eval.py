"""No primary ladder, private seed or retired model is used by these fixtures."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.llm_rsi.admission import evaluate, exam, pressure, report
from research.llm_rsi.admission.design import ARMS, K, SEARCH, SEEDS
from research.llm_rsi.admission.experiment import study
from research.llm_rsi.admission.public import challenges, supervise, valid_programs
from research.llm_rsi.admission.train import train_seed
from research.llm_rsi.design import DECISIONS
from research.llm_rsi.exam import append, opening
from research.llm_rsi.lab.runner import Study
from research.llm_rsi.metrics import numerators
from research.llm_rsi.policy import BUDGET, active, rng
from research.llm_rsi.records import digest, encode, load, manifest, save, write


def test_private_constructor_only_on_dummy_key(tmp_path, monkeypatch):
    dummy = tmp_path/"dummy"
    dummy.write_bytes(bytes(range(32)))
    monkeypatch.setattr(exam, "COMMITMENT", digest(dummy.read_bytes()))
    journal = tmp_path/"journal"
    with opening(journal, "test"):
        x, lengths = exam.ladder(dummy, journal)
    assert np.array_equal(lengths, np.repeat([6, 8, 10], 21))
    assert x[0, :6].tolist() == [3, 0, 3, 0, 3, 3]
    assert digest(x.tobytes()+lengths.tobytes()) == "85905b0d703829cc57f6709a4a844935b3d39e231e901523c8d9513c62ca070c"
    assert len(np.unique(x, axis=0)) == 63 and not x[~active(lengths)].any()
    for k, n in enumerate((2, 3, 3)):
        rows = x[k*21:k*21+21, :lengths[k*21]]
        assert ((rows[:-1] <= 2).sum(-1) == n).all()
        assert np.array_equal(rows[:-1].max(1), np.repeat(np.arange(3, 8), 4))
        assert len(set(rows[-1])) >= 3 and rows[-1].min() >= 3


def test_independent_state_interpreter(tmp_path):
    st = rng("c3-test")
    ops, lengths, answer = supervise(st, *challenges(st, 1000, 5), privileged=True)
    tokens = np.stack((answer, answer ^ 8, answer ^ 1), axis=1)
    log = tmp_path/"events"
    with opening(log, "public"):
        with exam.oracle_batch(log, {}, ops, lengths, tokens) as (target, valid):
            assert json.loads(log.read_text().splitlines()[-1])["event"] == "score"
            assert np.array_equal(target[:, :5], answer[:, :5] % 8)
            assert np.array_equal(valid, valid_programs(ops, lengths, tokens))
            assert valid[:, :2].all() and not valid[:, 2].any()


def test_pressure_reconstruction_and_floor(tmp_path, monkeypatch):
    monkeypatch.setattr(pressure, "SEEDS", (991,))
    for i, success in enumerate((False, True)):
        folder = tmp_path/str(i)
        (folder/"991").mkdir(parents=True)
        save(folder/"991/initial.npz", valid=np.full((63, DECISIONS, 1), success))
        pressure.run(folder, trials=2151)
        record = load(folder/"pressure/report.json")
        if success:
            assert not record["pass"] and record["trials"] == 0
            continue
        with np.load(folder/"pressure/decisions.npz", allow_pickle=False) as data:
            assert len(data["ids"]) == 126
            decisions = data["outcomes"]
        bits = np.unpackbits(np.load(folder/"pressure/flags.npy"), axis=-1, bitorder="little")
        for j, (rule, _) in enumerate(pressure.CASES):
            votes = np.where(bits[..., 25+min(j, 2), None], bits[..., :1], bits[..., :25])
            if rule == "shared5":
                admitted = votes[..., :5].sum(-1) >= 4
            else:
                totals = votes.sum(-1)
                admitted = (totals >= 14) & ((totals < 25) | bits[..., 28].astype(bool))
            assert np.array_equal(decisions[:, j] & 63, admitted.argmax(-1))
            assert np.array_equal(decisions[:, j] >> 6, admitted.any(-1))


def test_public_replay_and_collision_measure(tmp_path):
    config = dict(arms=("robust25", "perfect"), generations=1)
    train_seed(tmp_path, 991, **config)
    x, lengths = challenges(rng("fixture"), 7, 4)
    log = tmp_path/"journal"
    with opening(log, "public"):
        for name in ("a", "b"):
            (tmp_path/name).mkdir()
            evaluate.score_seed(tmp_path, tmp_path/name, log, name, 991, x, lengths, **config)
    assert manifest(tmp_path/"a/991") == manifest(tmp_path/"b/991")
    rows = load(tmp_path/"a/991/rows.json")
    assert len(rows) == 1+K*len(SEARCH)+2
    assert all(r["deployment_flops"]*9 == (r["g"]+1)*BUDGET for r in rows[:-2])
    assert rows[-2]["deployment_flops"]*9 == 10*BUDGET
    with np.load(tmp_path/"a/991/initial.npz", allow_pickle=False) as data:
        grades = data["grades_robust25"][:, :, 0]
        assert np.array_equal(data["index_robust25_10"], grades[:, :120].reshape(7, 12, 10).argmax(-1))
        probs = data["aliases"][:, :5]
        probs = probs/probs.sum(-1, keepdims=True)
        paths = np.array(list(np.ndindex(*(2,)*5)))
        direct = probs[:, np.arange(5), paths].prod(-1)
        assert np.allclose(data["collision_fraction"], 1/(32*(direct**2).sum(-1)))
        assert np.all(data["collision_fraction"] <= data["alias_diversity"] + 1e-12)


def test_report_on_complete_synthetic_layout(tmp_path):
    item = {m: .25 for m in (*report.METRICS, "exact@1", "unique", "alias_diversity",
                             "collision_fraction", "mean_token_entropy", "gap", "certified")}
    item.update(tp=500, fn=172, items=21, numerators=numerators(np.full(21, 32), np.ones(21)))
    rungs = {t: item for t in report.RUNGS}
    rungs["all"] = {**item, "items": 63, "tp": 1500, "fn": 516,
                    "numerators": numerators(np.full(63, 32), np.ones(63))}
    ranks = {"weights": {"w": 2.}, "activations": {"all": 1.5}}
    stress = {}
    for n in evaluate.WIDTHS:
        size = 63*(128//n)
        bins = {name: dict(hits=0, groups=0, items=0, expected_hits=0.)
                for name in ("low", "high", "boundary")}
        stress[str(n)] = dict(groups=size, tp=size//4, fn=0, predicted_accuracy=.25,
                              strata=bins, bounded=True, predicted_gap=.01, accuracy=.25)
    rules = ("rank", "cap", "shared5", "robust25", "perfect", "iid5")
    base = {"arm": "initial", "g": 0, "deployment_flops": BUDGET, "rungs": rungs, "ranks": ranks,
            "stress": {r: stress for r in rules}, "proposal": {r: {"gap": 0} for r in rules}}
    cells = [base] + [{**base, "g": g, "arm": arm, "deployment_flops": (g+1)*BUDGET,
                       "stress": stress, "training": {"selected_valid": 30, "selected": {"acceptance": .5}}}
                      for arm in ARMS+SEARCH for g in report.G]
    for seed in SEEDS:
        (tmp_path/str(seed)).mkdir()
        write(tmp_path/str(seed)/"rows.json", cells)
    (tmp_path/"pressure").mkdir()
    write(tmp_path/"pressure/report.json", {"pass": False, "trials": 0, "slates": 0})
    result = report.analyze(tmp_path)
    assert len(encode(result)) and len(result["contrasts"]) == 75
    assert result["passed_of_75"] == 0 and not result["numeric_gates"]
    assert result["sampling"]["pass"] and not result["discovery"]["pass"]
    (tmp_path/"pressure/report.json").write_text('{"pass":true,"trials":0,"slates":0}')
    with pytest.raises(ValueError, match="empty trial"):
        report.pressure(tmp_path, report.read(tmp_path))


def test_receipt_rejects_mutated_samples(tmp_path):
    env = SimpleNamespace(ACCESS=tmp_path/"journal", ARMS=(), SEEDS=(991,), K=0)
    run = Study(env, study.oracle, None, None, None)
    model = {"files": {"991/initial.npz": "sha"}}
    (tmp_path/"991").mkdir()
    tokens = np.array([1], np.uint8)
    save(tmp_path/"991/initial.npz", tokens=tokens)
    with opening(env.ACCESS, "fixture"):
        append(env.ACCESS, "read_seed", expected=exam.COMMITMENT)
        append(env.ACCESS, "construct_ladder")
        with pytest.raises(ValueError, match="missing or duplicate"):
            run.check_access("fixture", model, "fixture", tmp_path, finished=False)
        for rep in ("primary", "recheck"):
            append(env.ACCESS, "score", replica=rep, seed=991, arm="initial", g=0, prompts=63,
                   prompt_hash="fixture", model="sha", draws=128, tokens_hash=digest(tokens.tobytes()))
        assert run.check_access("fixture", model, "fixture", tmp_path, finished=False) == 2
        append(env.ACCESS, "release_seed")
    assert run.check_access("fixture", model, "fixture", tmp_path) == 2
    altered = deepcopy(model)
    altered["files"]["991/initial.npz"] = "changed"
    with pytest.raises(ValueError, match="checkpoint"):
        run.check_access("fixture", altered, "fixture", tmp_path)
    np.savez(tmp_path/"991/initial.npz", tokens=2*tokens)
    with pytest.raises(ValueError, match="token hash"):
        run.check_access("fixture", model, "fixture", tmp_path)
