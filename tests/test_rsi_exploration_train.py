"""Toy-only checks of exploration, public labels, selective gradients and training costs."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from research.llm_rsi.exam import opening
from research.llm_rsi.policy import BUDGET, F, S, Meter, deterministic, new_model, rng
from research.llm_rsi.records import load
from research.llm_rsi.train import adam
from research.llm_rsi.exploration import audit, design, exposure, task, train
from research.llm_rsi.exploration.evaluate import score_seed
from research.llm_rsi.exploration.prepare import producer, validate_work
from research.llm_rsi.exploration.sample import lattice, propose


def test_public_labels_and_balanced_exposure():
    assert np.array_equal(audit.TABLE, task.TABLE)
    for g in range(1, 6):
        ops, lengths, starts, marks = task.challenges(rng("toy-start", g), g)
        assert np.array_equal(np.bincount(starts[marks]), [60]*8)
        assert (ops[marks, 0] == g+2).all() and (ops[~marks, 0] <= max(g+1, 3)).all()
        assert (ops[:, 1:] < 3).all() and (lengths == 5).all()
        pairs = [task.labelled(rng("toy-labels", g), 100, full_generation=k, challenge_stream=rng("extra"))
                 for k in (None, g)]
        assert np.array_equal(pairs[0][0][:, 1:], pairs[1][0][:, 1:])
        assert np.array_equal(pairs[0][-1]//8, pairs[1][-1]//8)
        ops, lengths, starts, y = pairs[1]
        actions = np.stack([y, y ^ 8, y.copy(), y.copy()], axis=1)
        actions[:, 2, 1] ^= 1
        actions[:, 3, 5:] ^= 1
        assert task.correct(ops, lengths, starts, actions, first=True).all()
        assert (task.correct(ops, lengths, starts, actions) == [True, True, False, True]).all()
        assert (task.teacher_input(ops, starts, y).numpy()[:, 0] == ops[:, 0]*8+starts).all()


@deterministic
def test_switches_are_individual_and_logits_match():
    net = new_model(994).eval()
    ops, _, starts, _ = task.challenges(rng("counterfactual"), 4)
    ops, starts = ops[:20], starts[:20]
    base, half, free = [propose(net, ops, starts, eta, rng("toy-sampling"), Meter(), chunk=17)
                        for eta in (0., .5, 1.)]
    assert np.array_equal(free["tokens"][..., 0], half["uniform"])
    assert ((half["explore"].sum(-1) > 0) & (half["explore"].sum(-1) < 8)).any()
    assert np.array_equal(half["tokens"][..., 0],
                          np.where(half["explore"], free["tokens"][..., 0], base["tokens"][..., 0]))
    with torch.no_grad():
        first = net(torch.tensor((ops[:, 0]*8+starts).astype(np.int64))[:, None])[:, 0, :16]
    assert np.allclose(half["first_logits"], first.numpy()[:, None, :], atol=1e-5)
    assert np.allclose(lattice(np.array([[2.**-60, 2.**-53, 1.]])), [[2.**-53, 0, 1-2.**-53]], atol=0, rtol=0)


@deterministic
def test_only_target_tokens_have_ce():
    model, old = new_model(994), new_model(993)
    ops, lengths, starts, y = task.labelled(rng("toy-grad"), 5, full_generation=4)
    scores = np.array([[0, 0], [1, 1], [0, 1], [1, 0], [0, 0]])
    idx, mask = train.select("first50", scores, lengths)
    assert idx.tolist() == [0, 0, 1, 0, 0] and mask.sum() == 3
    assert train.select("whole50", scores, lengths)[1].sum() == 15
    with torch.no_grad():
        x = task.teacher_input(ops, starts, y)
        p = model(x)[:, :5, :16].log_softmax(-1)
        previous = old(x)[:, :5, :16].log_softmax(-1)
        ce = -sum(p[i, 0, int(y[i, 0])] for i in (1, 2, 3))
        kl = torch.nn.functional.kl_div(p, previous, log_target=True, reduction="sum")
        expected = float((ce+.5*kl)/25)
    loss = train.update(model, adam(model, .003), Meter(), ops, lengths, starts, y, mask, old)
    assert loss == pytest.approx(expected, abs=1e-6)


def test_toy_schedule_reconstructs_masks_and_choices(tmp_path, monkeypatch):
    train.train_seed(tmp_path, 994, generations=1)
    monkeypatch.setattr(audit, "SEEDS", (994,))
    monkeypatch.setattr(audit, "K", 1)
    audit.run(tmp_path)
    root = tmp_path/"994"
    for arm in design.ARMS:
        row = load(root/arm/"train_1.json")
        validate_work(row, 450)
        assert row["cost"]["flops"] == BUDGET == 7200*F+4680*S == 14560*3*S
    for arm in ("first50", "whole50", "frozen_local50"):
        with np.load(root/arm/"examples_1.npz") as data, np.load(root/"local50/examples_1.npz") as base:
            for key in ("starts", "ops", "tokens", "explore", "uniform", "coin", "anchor_target"):
                assert np.array_equal(data[key], base[key])
    assert (root/"local50/model_1.npz").read_bytes() == (root/"frozen_local50/model_1.npz").read_bytes()
    with np.load(root/"local50/examples_1.npz") as data:
        changed = dict(data)
    changed["learn"][13, 0] ^= True
    with pytest.raises(ValueError, match="decision replay"):
        audit.verify_cell(changed, load(root/"local50/train_1.json"))
    changed["learn"][13, 0] ^= True
    changed["coin"][0, 3] ^= 1
    with pytest.raises(ValueError, match="unreproducible panel"):
        audit.verify_cell(changed, load(root/"local50/train_1.json"))
    ops, lengths, _, _ = task.challenges(rng("toy-exam"), 4)
    dest, log = tmp_path/"toy", tmp_path/"log"
    dest.mkdir()
    with opening(log, "toy"):
        score_seed(tmp_path, dest, log, "toy", 994, ops[:6], lengths[:6], generations=1)
    scored = dest/"994"
    rows = load(scored/"rows.json")
    assert len(rows) == 1+len(design.SEARCH)*5+len(design.ARMS)
    assert next(r for r in rows if r["arm"] == "local50")["targets"]["7"]["trials"] == 480
    for arm in design.ARMS:
        with np.load(scored/f"{arm}_1.npz") as data:
            assert np.array_equal(data["index_8"], data["scores"].reshape(6, 16, 8).argmax(-1))
            if arm == "perfect":
                assert np.array_equal(data["scores"], data["valid"])
            else:
                counts = np.unpackbits(data["middle"], axis=-1, count=195).sum(-1)
                assert np.array_equal(data["scores"], data["coin"] < audit.CUTS[counts])


def test_heterogeneous_prefix_prediction():
    v = exposure.ROBUST
    q = np.array([[0., 1., 0., .5, .5, .3, 0., 1.]])
    expected, left = 0, 1
    for n, x in enumerate(q[0], 1):
        expected += left*x*float(v.a)
        left *= 1-x*float(v.a)-(1-x)*float(v.f)
        assert exposure.expected_hits(q, n).item() == pytest.approx(expected)


@pytest.mark.skipif(sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists(),
                    reason="macOS sandbox only")
def test_training_sandbox(tmp_path):
    producer.worker(tmp_path/"stage", 994, probe=True)
