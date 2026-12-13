"""Supplementary checks for the post-trial numerical diagnostic."""

import numpy as np
import pytest

from research.llm_rsi.phase2.trial1.prefix_audit import bound, compare


def paths():
    tokens = np.full((1, 15), 12, dtype=np.uint8)
    tokens[0, :5] = [0, 1, 8, 2, 8]
    scores = np.zeros((1, 15, 12), dtype=np.float32)
    scores[0, 2, 8] = 1
    return tokens, scores


def compare_one(tokens, logits, z, raw):
    return compare(np.array([3]), [(z[:, None], raw[:, None])], tokens, logits)


def test_unused_slots_padding_and_unshared_prefixes_are_ignored():
    tokens, logits = paths()
    z, raw = paths()
    z[0, :2] = [1, 0]
    raw[0, 0, 3:] = 99
    raw[0, 1:] = -5
    out = compare_one(tokens, logits, z, raw)
    assert out["greedy_conflict"] == out["changed_argmax"] == out["strict_reversal"] == 0
    assert out["max_abs"] == 0
    z, raw = paths()
    raw[0, 1, 0] = 9
    raw[0, 5:] = 10
    assert compare_one(tokens, logits, z, raw)["max_abs"] == 0


def test_legally_available_actions_distinguish_offsets_ties_and_reversals():
    tokens, logits = paths()
    z, raw = paths()
    raw[0, 1, 1:3] = 2
    out = compare_one(tokens, logits, z, raw)
    assert out["second_token"] == 1 and out["changed_argmax"] == out["strict_reversal"] == 0
    raw[0, 2, 2] = 1
    out = compare_one(tokens, logits, z, raw)
    assert out["changed_argmax"] == 1 and out["strict_reversal"] == 0
    raw[0, 2, 2] = 1.25
    assert compare_one(tokens, logits, z, raw)["strict_reversal"] == 1
    raw[0, 0, 1] = 1
    assert compare_one(tokens, logits, z, raw)["root"] == 1
    with pytest.raises(ValueError, match="greedy mismatch"):
        compare_one(tokens, raw, z, logits)


def test_disagreement_among_equal_batch_traces_and_wrong_archive(tmp_path):
    tokens, logits = paths()
    z, raw = paths()
    raw[0, 4, 8] = 0.5
    batches = [(tokens[:, None], logits[:, None]), (z[:, None], raw[:, None])]
    out = compare(np.array([3]), batches, tokens, logits)
    assert out["non_greedy_conflict"] == 1
    path = tmp_path / "fixture"
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        bound(path, "0" * 64)
