import copy

import numpy as np
import pytest
import torch

from research.llm_rsi.phase2 import design as d, loop, model, produce, protocol, public, runtime
from research.llm_rsi.phase2.crossover import audit, counts, fit, receipts


def test_public_interpreters_on_lengths_and_errors():
    x, z = public.problems(runtime.rng("fixture-check"), 5000, d.ARITIES, dev=True)
    assert not audit.grades(x, z).any()
    rng = runtime.rng("fixture-change")
    z = np.where((z >= 8) & (z < 12), rng.integers(8, 12, size=z.shape), z)
    assert set(audit.grades(x, z)) == {0, 1, 2, 3}
    x[0, 1:3] = [15, 20]
    with pytest.raises(ValueError):
        audit.grades(x, z)


def test_counts_roundtrip_and_stratification():
    arity, large = np.indices((5, 2, 768))[:2].reshape(2, -1)
    arity += 4
    rng = runtime.rng("fixture-ballots")
    data = {i: rng.integers(4, size=(3, counts.GROUPS*8)) for i in counts.MODELS}
    packed = {k: counts.cell(*v) for k, v in data.items()}
    blob = counts.encode(arity, large, packed)
    assert len(blob) == 35*7680
    n, k, observed = counts.decode(blob)
    np.testing.assert_array_equal(n, arity)
    np.testing.assert_array_equal(k, large)
    for key, row in data.items():
        np.testing.assert_array_equal(row, np.array(observed[key]).reshape(3, -1))
    for bad in (blob[:-1], b"5"+blob[1:], blob[:2]+b"?"+blob[3:], blob[:-1]+b"X"):
        with pytest.raises(ValueError):
            counts.decode(bad)


def test_probe_recount_preserves_both_panels(tmp_path, monkeypatch):
    s = 33579
    q, z = public.problems(runtime.rng("cross-tasks", s), counts.GROUPS, d.ARITIES, dev=True)
    z = np.repeat(z, 8, axis=0).astype(np.uint8)
    digits = runtime.rng("cross-digits", s).random(z.shape)
    # Force the admissible worked program at each step under any nonzero draw.
    raw = np.eye(13, dtype=np.float32)[z, :12]*1000
    scores = np.zeros((len(z), 3, 4), np.float32)
    scores[:, :2, 0] = 2
    inputs = dict(tasks=q, digits=digits)
    row = dict(z=z, raw=raw, lp=digits*0, A=scores, B=scores*0)
    monkeypatch.setattr(audit, "fields", lambda p: inputs if p.name == "input.npz" else row)
    data, gap, distinct = audit.endpoint(tmp_path, s)
    assert 1 <= distinct <= 7680 and gap == 0.
    for y, a, b in counts.decode(data)[2].values():
        assert not y.any() and (a == 2).all() and not b.any()
    inputs["digits"][0, 0] = -1.
    with pytest.raises(ValueError, match="uniforms"):
        audit.endpoint(tmp_path, s)


def test_all_receipts_required():
    h = runtime.sha(fit.LOCK)
    raw = dict(log="", outputs={})
    for s in receipts.SEEDS:
        for stage in ("start", "primary", "matched"):
            raw["log"] += f"{stage} {s} 2027-01-01T00:00:00Z\n"
        for stage in receipts.PASSES:
            raw["outputs"][f"{s}.{stage}"] = f"{s} {h} {s:064x} 8192\n"
    raw["log"] += "complete 2027-01-01T00:00:00Z\n"
    assert len(receipts.matched(raw)) == 16 and len(audit.roster()) == 71
    for change in ("time", "extra", "stdout", "missing", "digest", "lock"):
        bad = copy.deepcopy(raw)
        if change == "time":
            bad["log"] = "start 3101 2028-01-01T00:00:00Z\n" + bad["log"].split("\n", 1)[1]
        if change == "extra":
            bad["log"] += "warning\n"
        if change == "stdout":
            bad["outputs"]["3110.repeat"] += "other\n"
        if change == "missing":
            del bad["outputs"]["3110.repeat"]
        if change == "digest":
            bad["outputs"]["3110.repeat"] = f"3110 {h} {99:064x} 8192\n"
        if change == "lock":
            bad["outputs"]["3110.repeat"] = f"3110 {0:064x} {3110:064x} 8192\n"
        with pytest.raises(ValueError):
            receipts.matched(bad)


def test_readback_of_placebo_and_displaced_targets(tmp_path, monkeypatch):
    # Public-only fixture. CPU proposals from a fixed small model, no optimization.
    monkeypatch.setattr(protocol, "HISTORY", (1, 2))
    stream = 13579
    inputs = []
    for g in protocol.HISTORY:
        q, (x, z) = produce.teaching(stream, g)
        bank = (x[:d.ANCHORS], z[:d.ANCHORS])
        inputs.append((q, bank))
        runtime.save(tmp_path/f"public_{g}.npz", tasks=q, anchors=bank[0], answers=bank[1])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(202)
        net = model.Transformer(model.Shape(1, 16, 2))
    real = loop.sample
    monkeypatch.setattr(loop, "sample", lambda n, x, y, _, **kw: real(n, x, y, "cpu", **kw))

    def opinion(panel, tasks, *args):
        raw = np.zeros((len(tasks), 3, 4))
        if panel:
            raw[::d.WIDTH*2, :, 0] = 20
        return raw

    def checkpoint(path, _):
        path.write_text(str(path.relative_to(tmp_path)))
        return runtime.sha(path)

    monkeypatch.setattr(loop, "opinions", opinion)
    monkeypatch.setattr(runtime, "save_model", checkpoint)
    monkeypatch.setattr(loop, "adapt", lambda *args: np.ones((d.UPDATES, 2)))
    for i in fit.STUDENTS:
        past = []
        for g, (q, bank) in enumerate(inputs, 1):
            fit.update(tmp_path/i/str(g), net, i != "B", q, bank, past, i, stream, g)
    manifests = runtime.manifest(tmp_path)
    visits, worst = audit.training(tmp_path, manifests, "initial", stream)
    assert [v["pseudo"] for v in visits] == [384, 384, 0, 0, 0, 0]
    assert [v["selected"] for v in visits] == [384, 384, 0, 0, 384, 384]
    assert [v["replay"] for v in visits] == [0, 256]*3 and worst < 1e-12
    manifests["A/1/policy.npz"] = "initial"
    with pytest.raises(ValueError, match="unchanged policy"):
        audit.training(tmp_path, manifests, "initial", stream)
