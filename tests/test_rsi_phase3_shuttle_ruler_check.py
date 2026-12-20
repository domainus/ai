"""Audit the paired grade without loading Qwen or executing native search."""
import json

import numpy as np
import pytest

from research.llm_rsi.phase3 import shuttle_ruler_check as audit


def test_budget_charges_timeouts_and_full_witnesses():
    audit.budget([1, 30], 2, 10)
    audit.budget([1, 40], 2, 10)
    for work in ([0, 0], [1, 29], [0, 39], [2, 41], [3, 30]):
        with pytest.raises(AssertionError):
            audit.budget(work, 2, 10)


def test_saved_masks_reproduce_swaps_and_reject_bad_gate():
    data = json.loads((audit.HERE/"shuttle-ruler-9378.json").read_text())
    pairs, scores = audit.check(data)
    assert pairs.shape == (6, 8, 2)
    np.testing.assert_array_equal(pairs[0, :, 0], pairs[0, :, 1])
    changed = data["gate"].copy()
    changed["swaps"] = not changed["swaps"]
    with pytest.raises(AssertionError):
        audit.gate(dict(data, gate=changed), scores)


def test_pair_spread_ignores_singletons_and_preserves_menu_multiplicity():
    from research.llm_rsi.phase3.shuttle_ruler_diagnostic import margin_rms

    # Menus 0 and 1 have overlapping pairs. Event 3 is never scored.
    rank = np.array([0, 1, 0, 1, 0, 2, 3, 4])
    z = np.array([0., 1., 3., 0.])
    scores = np.column_stack((z, 2*z+4))
    scores[3, 1] = 1000
    expected = np.sqrt((1+9+4+1)/4)
    np.testing.assert_allclose(margin_rms(rank, scores), [expected, 2*expected])
