"""Public-only fixtures for the copied-judgment experiment."""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pytest

from research.llm_rsi.admission import panels, public
from research.llm_rsi.admission.prepare import worker
from research.llm_rsi.admission.train import train_seed
from research.llm_rsi.policy import BUDGET, active, rng
from research.llm_rsi.records import load


def test_task_definition_and_label_boundary():
    for j in range(8):
        keys = [sha256(f"domainus-rsi-c3/{j}/{x}".encode()).hexdigest() for x in range(8)]
        for x in range(8):
            value = (x+j+1) % 8 if j < 3 else sum(k < keys[x] for k in keys)
            assert public.TABLE[j, x] == value
        assert sorted(public.TABLE[j]) == list(range(8))
    stream = rng("example")
    for g in range(1, 6):
        ops, lengths = public.challenges(stream, 1000, g)
        assert (lengths == 5).all() and not ops[:, 5:].any() and ops.max() == g+2
        novel = (ops >= 3).sum(1)
        assert set(novel) == ({1} if g == 1 else {1, 2})
        assert ((ops == g+2).sum(1) <= 1).all()
        with pytest.raises(ValueError):
            public.supervise(stream, ops, lengths)
        _, _, truth = public.supervise(stream, ops, lengths, privileged=True)
        pairs = np.stack([truth, truth ^ 8, truth ^ 1], axis=1)
        pairs[:, :, 5:] = 0
        valid = public.valid_programs(ops, lengths, pairs)
        assert valid[:, :2].all() and not valid[:, 2].any()


def test_exact_counts_for_every_drift_state():
    draws = np.arange(7200, dtype=np.uint16)[None, :]
    for count in range(901):
        grades = panels.raw_grades(np.array([False, True]), count, draws)
        assert np.array_equal((grades == 2).sum(1), [2700-2*count, 225])
        assert np.array_equal((grades == 1).sum(1), [900, 6525])
    assert panels.channel("iid5", 0) == panels.channel("iid5", 900)
    assert panels.channel("rank", 0) != panels.channel("rank", 900)


def test_first_grade_copy_and_coin_only_at_all_middle():
    n = 125
    grades = np.zeros((n, 25), dtype=np.uint8)
    coin = np.arange(n)
    for j in range(26):
        grades[:, :j] = 1
        hits = panels.admit("robust25", grades, coin)
        assert hits.sum() == (0 if j < 14 else 125 if j < 25 else 31)
        assert panels.admit("shared5", grades, coin).sum() == (0 if j < 4 else 125)
    grades[:, 1:] = 2
    copied = panels.replicate(grades, coin)
    assert (copied[:50] == 1).all() and np.array_equal(copied[50:], grades[50:])
    assert panels.admit("robust25", copied, coin).sum() == 31
    assert not panels.admit("robust25", grades*0, coin).any()
    assert np.argmax(np.zeros(8, int)) == 0


def test_order_invariance_and_reconstructable_winners(tmp_path):
    arms = ("robust25", "frozen_robust25", "shared5", "perfect", "full_sft", "anchor_sft")
    first, second = tmp_path/"first", tmp_path/"second"
    train_seed(first, 992, arms=arms, generations=1)
    train_seed(second, 992, arms=arms[::-1], generations=1)
    assert load(first/"manifest_992.json") == load(second/"manifest_992.json")
    folder = first/"992"
    for arm in arms:
        stats = load(folder/arm/"train_1.json")
        assert stats["cost"]["flops"] == BUDGET
        with np.load(folder/arm/"examples_1.npz", allow_pickle=False) as raw:
            if arm.endswith("sft"):
                assert (raw["ops"].max() <= 2) == (arm == "anchor_sft")
                assert raw["target"].shape == (224, 65, 10)
                continue
            assert (raw["anchor_ops"] <= 2).all()
            assert not raw["ops"][~active(raw["lengths"])].any()
            valid = public.valid_programs(raw["ops"], raw["lengths"], raw["tokens"])
            assert np.array_equal(valid, raw["valid"])
            if arm == "perfect":
                admission = valid
            else:
                assert raw["draws"].shape == (900, 8, 25)
                middle = ((raw["draws"] >= np.where(valid, 225, 1800)[..., None]) &
                          (raw["draws"] < np.where(valid, 6750, 2700)[..., None]))
                middle[raw["copy"] < 50] = middle[raw["copy"] < 50, :1]
                if arm == "shared5":
                    admission = middle[..., :5].sum(-1) >= 4
                else:
                    k = middle.sum(-1)
                    admission = (k >= 14) & ((k != 25) | (raw["coin"] < 31))
            assert np.array_equal(admission, raw["scores"])
            assert np.array_equal(admission.argmax(-1), raw["selected"])
            assert valid[np.arange(900), raw["selected"]].sum() == stats["selected_valid"]
    assert (folder/"robust25/model_1.npz").read_bytes() == (folder/"frozen_robust25/model_1.npz").read_bytes()


@pytest.mark.skipif(sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists(),
                    reason="canonical macOS host only")
def test_staged_worker_cannot_read_canary_or_import_evaluator(tmp_path):
    worker(tmp_path / "empty", 991, probe=True)
