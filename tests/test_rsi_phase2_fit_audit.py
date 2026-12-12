import json
from pathlib import Path

import numpy as np
import pytest
import torch

from research.llm_rsi.phase2 import design, fit_audit, loop, protocol, public
from research.llm_rsi.phase2.model import Shape, Transformer
from research.llm_rsi.phase2.pilot_audit import verify
from research.llm_rsi.phase2.runtime import manifest, rng, sha, write
from research.llm_rsi.phase2.views import JUDGES


def test_hash_and_membership_precede_scoring(tmp_path):
    (tmp_path/"a").write_bytes(b"evidence")
    path = tmp_path/"manifest.json"
    write(path, manifest(tmp_path))
    digest = sha(path)
    assert verify(tmp_path, digest)["a"] == sha(tmp_path/"a")
    with pytest.raises(ValueError, match="different"):
        verify(tmp_path, "0"*64)
    (tmp_path/"a").write_bytes(b"Evidence")
    with pytest.raises(ValueError, match="a"):
        verify(tmp_path, digest)
    (tmp_path/"extra").write_bytes(b"")
    with pytest.raises(ValueError, match="membership"):
        verify(tmp_path, digest)


def test_pinned_producer_and_counts():
    root = Path(fit_audit.__file__).parent
    index = json.loads((root/"trial1/producer.json").read_bytes())
    for k, v in {**index["runtime"]["sources"], **index["extra"]}.items():
        assert sha(root/k) == v
    assert len(fit_audit.expected()) == 312
    assert sum(k.endswith("policy.npz") for k in fit_audit.expected()) == 45
    assert sum(k.endswith("slates.npz") for k in fit_audit.expected()) == 35
    assert len(set(a for a, *_ in protocol.comparisons())) == 79
    f = Shape().flops()
    assert f == sum(a.flops() for a in JUDGES) == 3181387776
    assert f*(6*protocol.STEPS*design.BATCH+3*protocol.STEPS*design.BATCH//4) == 22517506363097088
    assert sum(design.work(a)["training_flops"] for a in design.ARMS)*5 == 3518360369233920


def test_independent_recount_rejects_wrong_selector_and_temperatures(monkeypatch):
    torch.manual_seed(34)
    monkeypatch.setattr(design, "GROUPS", 12)
    x, _ = public.problems(rng(9), 12, role="query")
    net = Transformer(Shape(1, 16, 2))
    panel = [Transformer(Shape(1, 16, 2, 4)) for _ in range(3)]
    for arm in design.RECURSIVE:
        row = loop.slate(net, panel, x, arm, 99, 3, "cpu")
        truth = (public.grade(np.repeat(x, design.WIDTH, axis=0), row["z"]) == public.EXACT
                 if arm == "perfect" else None)
        row["winner"] = loop.choose(arm, row["logits"], row["coin"], truth)
        delta, info = fit_audit.check_slate(row, x, arm, 99, 3)
        assert delta < 1e-12 and info["rotated"] == (0 if arm == "native" else 96)
        changed = row["winner"].copy()
        changed[0] = (changed[0]+1) % design.WIDTH
        with pytest.raises(ValueError, match="selector"):
            fit_audit.check_slate(dict(row, winner=changed), x, arm, 99, 3)
        with pytest.raises(ValueError, match="temperature"):
            fit_audit.check_slate(dict(row, hot=~row["hot"]), x, arm, 99, 3)
        with pytest.raises(ArithmeticError):
            fit_audit.check_slate(dict(row, lp=row["lp"]+.01), x, arm, 99, 3)
