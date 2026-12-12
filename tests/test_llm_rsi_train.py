"""Public-only transducer, compute and isolation tests. No test-set construction."""

from collections import Counter
import itertools
import sys

import numpy as np
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode

from research.llm_rsi import isolation
from research.llm_rsi.law import FIXED, PERFECT
from research.llm_rsi.policy import (
    BUDGET, F, HORIZON, Meter, S, active, checkpoint, cost, inputs, new_model, path_mass, restore, rng, rollout,
)
from research.llm_rsi.public import check_transitions, choose, grades, labels, prompts
from research.llm_rsi.records import load, manifest, save, validate
from research.llm_rsi.train import train_seed


@pytest.fixture(autouse=True)
def math_backend():
    torch.set_num_threads(1)
    with sdpa_kernel(SDPBackend.MATH):
        yield


class CountProducts(TorchDispatchMode):
    def __init__(self):
        self.flops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
            x, y = args
            self.flops[str(func)] += 2 * x.numel() * y.size(-1)
        return func(*args, **(kwargs or {}))


def test_measured_dense_matrix_products():
    net = new_model(123)
    for t in range(1, HORIZON + 1):
        with CountProducts() as record:
            y = net(torch.zeros(3, t, dtype=torch.int64))[..., :16]
            assert sum(record.flops.values()) == 3 * cost(t)
            y.sum().backward()
            assert sum(record.flops.values()) == 9 * cost(t)
    assert F * 12 == S * 65
    assert 7200 * F + 1170 * 4 * S == BUDGET == 14560 * 3 * S == 22140518400
    with pytest.raises(ValueError, match="FLOP"):
        Meter().report(BUDGET)


def test_public_transition_check_all_operator_pairs():
    op = np.array([(*pair, 1, *([0] * 7)) for pair in itertools.product(range(8), repeat=2)], np.uint8)
    lengths = np.full(64, 3)
    target = labels(op, lengths, rng("aliases"))
    expected = (op[:, 0] * (1 + 2 * (op[:, 1] % 4)) + op[:, 1]) % 8
    assert np.array_equal(target[:, 1] % 8, expected)
    tok = np.stack([target ^ 8, target.copy(), target.copy()], 1)
    tok[:, 1, 1] ^= 1
    tok[:, 2, 3:] ^= 1
    assert np.array_equal(check_transitions(op, lengths, tok), np.tile([True, False, True], (64, 1)))
    with pytest.raises(ValueError):
        prompts(rng("forbidden"), 3, 6)
    with pytest.raises(ValueError):
        labels(op, lengths + 3, rng("forbidden"))


def test_score_ties_boundaries_and_selection():
    noise = np.array([[0., .03125, .9375], [0., .25, .375]])
    truth = np.array([[True] * 3, [False] * 3])
    assert np.array_equal(grades(truth, noise, FIXED), [[2, 1, 0], [2, 1, 0]])
    assert np.array_equal(grades(truth, noise, PERFECT), truth.astype(np.uint8))
    s = np.array([[1, 2, 2], [0, 0, 0], [0, 1, 1]])
    assert np.array_equal(choose(s, cap=False), [1, 0, 1])
    assert np.array_equal(choose(s, cap=True), [0, 0, 1])


def test_uniform_mass_aliases_and_logp(tmp_path):
    ops, lengths = prompts(rng("x"), 12)
    target = labels(ops, lengths, rng("y"))
    net = new_model(123)
    for param in net.parameters():
        param.data.zero_()
    p, _ = path_mass(net, ops, lengths, target)
    np.testing.assert_allclose(p, 8. ** (-lengths.astype(int)))
    meter = Meter()
    draws = rollout(net, ops, 5, rng("draw"), meter, chunk=14, reference=net)
    np.testing.assert_allclose(draws["logp"], -np.log(16))
    np.testing.assert_allclose(draws["entropy"], np.log(16))
    assert not draws["kl"].any()
    assert meter.report(60 * F)["backward"] == {}
    checkpoint(net, tmp_path / "model.npz")
    copied = restore(tmp_path / "model.npz")
    assert all(torch.equal(a, b) for a, b in zip(net.parameters(), copied.parameters()))


def test_no_future_tokens_and_logp_recomputation():
    net = new_model(123)
    ops, lengths = prompts(rng("x"), 17)
    target = labels(ops, lengths, rng("y"))
    y = inputs(ops, target)
    assert torch.equal(y, inputs(ops, target ^ 8))
    y2 = y.clone()
    y2[:, 3:] = (y2[:, 3:] + 1) % 64
    assert torch.equal(net(y)[:, :3], net(y2)[:, :3])
    logs = rollout(net, ops, 1, rng("sample"), Meter())
    tok = logs["tokens"][:, 0]
    full = net(inputs(ops, tok))[..., :16].double().log_softmax(-1)
    observed = full.detach().numpy()[np.arange(len(tok))[:, None], np.arange(10), tok]
    np.testing.assert_allclose(observed, logs["logp"][:, 0], rtol=0, atol=2e-6)
    assert active(lengths).sum() == lengths.sum()


def test_one_generation_and_trace_replay(tmp_path):
    args = dict(arms=("rank", "cap", "frozen_cap"), schedule=(3,))
    train_seed(tmp_path, 77, 8, **args)
    directory = tmp_path / "77"
    hashes = load(tmp_path / "manifest_77.json")
    validate(directory, hashes)
    assert hashes["cap/model_1.npz"] == hashes["frozen_cap/model_1.npz"]
    assert hashes["cap/model_1.npz"] != hashes["rank/model_1.npz"]
    for arm in args["arms"]:
        row = load(directory / arm / "train_1.json")
        assert row["cost"]["flops"] == BUDGET
        with np.load(directory / arm / "examples_1.npz") as ex:
            valid = check_transitions(ex["ops"], ex["lengths"], ex["tokens"])
            assert np.array_equal(valid, ex["valid"])
            i = choose(grades(valid, ex["noise"], FIXED), cap=arm != "rank")
            assert np.array_equal(i, ex["selected"])
            assert int(valid[np.arange(900), i].sum()) == row["selected_valid"]
    with pytest.raises(FileExistsError):
        train_seed(tmp_path, 77, 8, **args)
    (directory / "tampered").touch()
    with pytest.raises(ValueError, match="tampered"):
        validate(directory, hashes)
    with pytest.raises(ValueError, match="nonfinite"):
        save(tmp_path / "bad.npz", x=np.array([np.nan]))


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS process sandbox")
def test_sandbox_blocks_private_canary(tmp_path, monkeypatch):
    for var in ["TMPDIR", "TMP", "TEMP"]:
        monkeypatch.setenv(var, str(tmp_path))
    isolation.worker(tmp_path / "training", check_isolation=True)
    with pytest.raises(ValueError, match="probe"):
        isolation.worker(tmp_path, check_isolation=True)
