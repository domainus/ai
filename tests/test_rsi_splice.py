"""Program-block switches cannot introduce new labels or change archived paths."""

import numpy as np
import pytest

from research.llm_rsi.diagnostics.splice import blocks, contrast


def test_padding_alias_choice_and_joint_check():
    pair = np.full((63, 10, 2), .25)
    joint = (.5**np.repeat((6, 8, 10), 21))
    result = blocks(pair, joint)
    assert np.array_equal(result[0]*result[1], joint)
    pair[0, 7] = 0
    assert np.array_equal(blocks(pair, joint), result)
    pair[0, 2] = [.5, 0.]
    assert np.array_equal(blocks(pair, joint), result)
    pair[0, 1] = [.25, 0.]
    with pytest.raises(ValueError):
        blocks(pair, joint)


def test_path_attribution_respects_null_effect_and_reversal():
    r = np.random.default_rng(100)
    old, new = r.random((2, 2, 16, 63))
    for k in (1, 64):
        fwd, rev = contrast(new, old, k), contrast(old, new, k)
        for key in ("first_average", "later_average", "net"):
            assert fwd[key] == -rev[key]
        for i, key in enumerate(("first_average", "later_average")):
            hybrid = new.copy()
            hybrid[i] = old[i]
            assert contrast(hybrid, old, k)[key] == 0
