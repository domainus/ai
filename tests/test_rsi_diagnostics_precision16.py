import numpy as np
import pytest

from research.llm_rsi.diagnostics.precision16 import classify, reference


def test_aggregate_pair_and_boundary_digits():
    row = np.zeros(16)
    assert reference(row, 0)[2] == 0
    assert reference(row, 1/16)[2] == 1
    assert reference(row, 15/16)[2] == 15
    row[[2, 10]] = 32
    odds, mass, _ = reference(row)
    assert float(odds) == pytest.approx(32-np.log(7)) and mass > 0


def test_keep_padding_distinct_and_fail_on_alignment():
    x = np.zeros((1, 3, 10, 16))
    x[0, :, 8, 2] = 34
    active = np.ones(x.shape[:-1], bool)
    active[0, 0, 8:] = False
    token = np.zeros_like(active, np.uint8)
    token[:, :, 8] = 2
    digit = np.full(active.shape, .1)
    valid = np.array([[True, False, True]])
    a = classify(x, active, digit, token, valid)
    assert (a["exceptions"], a["active_exceptions"], a["valid_rollouts"]) == (3, 2, 1)
    assert a["affected_prompts"] == 1 and a["replayed"] == 3
    token[0, 1, 8] = 1
    with pytest.raises(ValueError, match="draw differs"):
        classify(x, active, digit, token, valid)
