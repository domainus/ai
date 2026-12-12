import ast
from pathlib import Path

import numpy as np
import torch

from research.llm_rsi.phase2 import deploy, design, public
from research.llm_rsi.phase2.model import Shape, Transformer, legal
from research.llm_rsi.phase2.pilot_audit import recount
from research.llm_rsi.phase2.runtime import rng
from research.llm_rsi.phase2.syntax import STEPS
from research.llm_rsi.phase2.syntax import check_programs


def test_blind_worker_has_no_trainer_or_labels():
    package = Path(deploy.__file__).parent
    allowed = {"__init__", "design", "protocol", "deploy", "model", "runtime", "syntax", "views"}
    for name in allowed:
        tree = ast.parse((package/f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                links = [node.module] if node.module else [n.name for n in node.names]
                assert set(links) <= allowed
    assert len(set(deploy.panels())) == 46
    assert design.POOL == 1408 and design.DECISIONS == 128


def test_two_way_prefix_replay_and_greedy(monkeypatch):
    torch.manual_seed(441)
    monkeypatch.setattr(design, "DECISIONS", 6)
    monkeypatch.setattr(design, "POOL", 14)
    x, _ = public.problems(rng("public inference"), 12, tuple(range(3, 9)), dev=True)
    stream = deploy.noise(x, 189, 14)
    panel = [Transformer(Shape(1, 16, 2, 4)).eval() for _ in range(3)]
    net = Transformer(Shape(2, 32, 2)).eval()
    b = deploy.cell(net, net, panel, x, stream, "cpu", batch=24)
    m = b["z"][:, :6].copy()
    check_programs(x, b["greedy"])
    same = deploy.cell(net, net, panel, x, stream, "cpu", m, batch=24)
    for label in ("z", "lp", "raw", "native", "rotated"):
        np.testing.assert_array_equal(b[label][:, :6], same[label])
    for label in ("prior", "reverse"):
        np.testing.assert_array_equal(same[label], same["raw"])
    assert b["activations"].shape == (2, 12, 32)
    assert same["raw"].shape == (12, 6, 15, 12)
    assert (b["native"][:, :, 0] == b["rotated"][:, :, 0]).all()
    assert not np.array_equal(b["native"], b["rotated"])
    masks, live = legal(torch.from_numpy(x).long(), torch.from_numpy(b["greedy"]).long())
    arg = np.where(masks.numpy(), b["greedy_logits"], -np.inf).argmax(2)
    assert np.array_equal(arg[live.numpy()], b["greedy"][live.numpy()])
    other = Transformer(Shape(2, 32, 2)).eval()
    changed = deploy.cell(other, net, panel, x, stream, "cpu", m, batch=24)
    assert (m != changed["z"]).any()
    assert recount(np.repeat(x, 6, axis=0), changed["z"].reshape(-1, STEPS),
                   changed["raw"].reshape(-1, STEPS, 12),
                   stream["digits"][:, :6].reshape(-1, STEPS),
                   changed["lp"].reshape(-1, STEPS)) < 1e-12
    # Same prefix through the first disagreement gives identical conditional distributions.
    agree = np.cumsum(m != changed["z"], axis=2) == 0
    prefix = np.pad(agree[:, :, :-1], ((0, 0), (0, 0), (1, 0)), constant_values=True)
    np.testing.assert_array_equal(changed["reverse"][prefix], changed["raw"][prefix])
    np.testing.assert_array_equal(changed["prior"][prefix], same["raw"][prefix])


def test_disjoint_stream_names_and_uncloned_development_digits():
    from research.llm_rsi.phase2 import dryrun, protocol, runtime
    keys = [(tag, s) for s in (*protocol.RUNS, dryrun.STREAM)
            for tag in ("exam-digits", "exam-coin", "exam-views")]
    keys += [("serving-permutations", s, g, k) for s in (*protocol.RUNS, dryrun.STREAM)
             for g in protocol.HISTORY for k in protocol.K]
    assert len(set(runtime.seed(*key) for key in keys)) == len(keys)
    # Only generate the rehearsal stream. This checks wiring and shape, not PRNG quality.
    x = dryrun.fixtures()
    digits = deploy.noise(x, dryrun.STREAM, design.POOL)["digits"][:, :128]
    assert np.unique(digits.reshape(-1, STEPS), axis=0).shape == (96*128, STEPS)


def test_development_dispatch_rejects_another_domain_or_extra_field(tmp_path):
    import pytest
    from research.llm_rsi.phase2 import dryrun, runtime
    path = tmp_path/"public.npz"
    x = dryrun.fixtures()
    runtime.save(path, tasks=x)
    digest = runtime.sha(path)
    np.testing.assert_array_equal(deploy.prompt_file(path, digest, dryrun.STREAM), x)
    with pytest.raises(ValueError, match="domain"):
        deploy.prompt_file(path, digest, deploy.p.RUNS[0])
    with pytest.raises(ValueError, match="receipt"):
        deploy.prompt_file(path, "bad", dryrun.STREAM)
    extra = tmp_path/"bad.npz"
    runtime.save(extra, tasks=x, answer=np.array([1]))
    with pytest.raises(ValueError, match="unlabelled"):
        deploy.prompt_file(extra, runtime.sha(extra), dryrun.STREAM)
