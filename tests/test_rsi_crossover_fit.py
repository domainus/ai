import json
from pathlib import Path

import numpy as np
import pytest

from research.llm_rsi.phase2 import design as d, loop, protocol, public, runtime
from research.llm_rsi.phase2.crossover import bind, fit


def test_locked_starts_and_cost():
    lock = json.loads(fit.LOCK.read_bytes())
    assert lock == bind.binding()
    assert lock["worker"]["PLAN.md"] == "2106567986652d8b3eb8c6f447af1d7ab405dfe0ff903714c62c23b50e3612a9"
    assert len(protocol.RUNS) == 16
    for s in protocol.RUNS:
        assert fit.partner(fit.partner(s)) == s and abs(fit.partner(s)-s) == 1
    with pytest.raises(ValueError):
        fit.partner(3117)
    f = d.work("early")["policy_forward"]
    cost = len(fit.STUDENTS)*len(protocol.HISTORY)*d.work("early")["training_flops"]
    assert fit.GROUPS*d.WIDTH == 60*1024
    cost += len(fit.MODELS)*fit.GROUPS*d.WIDTH*(1+len(fit.PANELS))*f
    assert len(protocol.RUNS)*cost == 56_293_765_907_742_720


def test_seven_inputs_and_tamper(tmp_path, monkeypatch):
    monkeypatch.setattr(fit, "ROOT", tmp_path)
    lock = {"inputs": {}}
    for s in (3101, 3102):
        folder = tmp_path/"trial1"/"trained"/str(s)
        folder.mkdir(parents=True)
        for k in bind.CHECKPOINTS:
            (folder/k).write_text(f"{s}/{k}")
            lock["inputs"][f"{s}/{k}"] = runtime.sha(folder/k)
    files, used = fit.inputs(3101, lock)
    assert len(files) == len(used) == 7
    assert "3102/policy_4096.npz" not in used
    files[3102, "judge2.npz"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        fit.inputs(3101, lock)


def test_placebo_removes_only_winners(tmp_path, monkeypatch):
    q, z = public.problems(runtime.rng("fixture-query"), d.GROUPS, role="query")
    bank = public.problems(runtime.rng("fixture-anchor"), d.ANCHORS, role="anchor")
    digits = np.arange(d.GROUPS*d.WIDTH)
    logits = np.zeros((len(digits), 3, 4))
    logits[1::16, :, 0] = 10
    row = dict(queries=q, z=np.repeat(z, d.WIDTH, 0), logits=logits, coin=digits % 3)
    monkeypatch.setattr(loop, "slate", lambda *args: row.copy())
    monkeypatch.setattr(loop, "adapt", lambda *args: np.ones((d.UPDATES, 2)))
    monkeypatch.setattr(runtime, "save_model", lambda *args: "stub")
    monkeypatch.setattr(public, "grade", lambda *args: pytest.fail("grading during updates"))
    batches = {}
    for student in fit.STUDENTS:
        dest = tmp_path/student
        fit.update(dest, Stub(), None, q, bank, [bank], student, 12345, 2)
        budget = json.loads((dest/"budget.json").read_bytes())
        assert budget["selected"] == d.GROUPS//2 and budget["retained"] == 256
        assert budget["pseudo"] == (0 if student == "P" else d.GROUPS//2)
        with np.load(dest/"targets.npz") as f:
            batches[student] = dict(f)
    keep = batches["A"]["source"] <= 0
    assert (batches["P"]["source"] <= 0).all()
    for k in ("source", "index", "tasks", "z", "rotation"):
        np.testing.assert_array_equal(batches["A"][k], batches["B"][k])
        np.testing.assert_array_equal(batches["A"][k][keep], batches["P"][k][keep])


class Stub:
    def eval(self):
        return self

    def requires_grad_(self, flag):
        assert not flag
        return self


def test_probe_crosses_panels_without_grades(tmp_path, monkeypatch):
    monkeypatch.setattr(fit, "GROUPS", 100)
    monkeypatch.setattr(public, "grade", lambda *args: pytest.fail("grading during probes"))
    monkeypatch.setattr(runtime, "restore", lambda path, *args: Stub())
    calls = []

    def sample(net, x, digits, device, *, size):
        assert size == 1024 and device == "cuda" and public.development(x).all()
        calls.append(digits.copy())
        return np.zeros((len(x), 15), np.uint8), np.zeros((len(x), 15, 12)), digits

    def opinions(panel, x, z, native, device, *, size):
        assert size == 1024 and not native.any() and native.shape == (800, 3)
        return np.full((len(x), 3, 4), panel)

    monkeypatch.setattr(fit.pilot, "sample", sample)
    monkeypatch.setattr(fit.views, "opinions", opinions)
    dest = tmp_path/"probe"
    fit.probe(dest, dict.fromkeys(fit.MODELS, Path("dummy")), {"A": 1, "B": 2}, 9999)
    assert len(calls) == 4 and all(np.array_equal(calls[0], a) for a in calls)
    for i in fit.MODELS:
        with np.load(dest/f"{i}.npz") as f:
            assert (f["A"] == 1).all() and (f["B"] == 2).all()
