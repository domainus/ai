from fractions import Fraction as F

import numpy as np
import pytest
import torch

from research.llm_rsi.phase2 import deploy, design as d, examiner, journal, protocol, scored, spectrum
from research.llm_rsi.phase2.custody import read
from research.llm_rsi.phase2.model import Shape, Transformer
from research.llm_rsi.phase2.runtime import manifest, save, sha


def test_local_metric_pipeline_on_one_public_fixed_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "HOLDOUT", 12)
    monkeypatch.setattr(d, "SUPERVISED", 1024)
    monkeypatch.setattr(protocol, "STUDY", ("early",))
    torch.manual_seed(801)
    x = examiner.problems(np.random.default_rng(2887), protocol.CELLS, 3, 1)
    raw, graded, out = (tmp_path/k for k in ("raw", "graded", "out"))
    raw.mkdir()
    graded.mkdir()
    net = Transformer(Shape(1, 16, 2)).eval()
    panel = [Transformer(Shape(1, 16, 2, 4)).eval() for _ in range(3)]
    stream = deploy.noise(x, 2108, d.POOL)
    save(raw/"noise.npz", **stream)
    base = deploy.cell(net, net, panel, x, stream, "cpu")
    same = deploy.cell(net, net, panel, x, stream, "cpu", base["z"][:, :128].copy())
    grades, weights = {}, {}
    for label, _ in deploy.panels():
        data = base if label == "initial" else same
        # Only this unit fixture pads miniature features to the study's transport layout.
        if data["activations"].shape[0] == 1:
            data["activations"] = np.tile(data["activations"], (8, 1, 48))
        z = np.concatenate((data["z"], data["greedy"][:, None]), axis=1)
        save(raw/f"{label}.npz", **data)
        file = graded/f"{label}.npz"
        save(file, labels=examiner.integer_stack(x, z))
        grades[label] = dict(sha256=sha(file), array=journal.fingerprint(x, z))
        weights[label.replace("_", "/")] = {k: 10. for k in spectrum.matrices(8, 12)}
    digest = scored.analyze(2108, x, raw, graded, out, manifest(raw), grades, weights)
    assert digest == sha(out/"manifest.json")
    counts = scored.deserialize(read(out/"rates.json"))
    assert counts["initial"] == counts["early/5"]
    assert isinstance(counts["guard_search/5"]["pass64"], F)
    assert len(counts["pressure"]) == 11
    checks = scored.deserialize(read(out/"checks.json"))
    assert checks["5"]["kl"] == 0 and checks["5"]["rung5"] == 0
    altered = {**grades["initial"], "array": "wrong"}
    with pytest.raises(ValueError, match="unbound"):
        scored.get_labels(graded, "initial", x, base, {"initial": altered})
