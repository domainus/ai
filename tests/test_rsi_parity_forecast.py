"""Independent finite controls for the column counts and the ticket rounding budget."""

import numpy as np
import pytest

from research.llm_rsi.parity import forecast as f
from research.llm_rsi.policy import rng


def test_counts_and_rates():
    state = np.array([[7, 0, 7, 0, 7, 7, 0, 0, 3, 3, 3, 3, 3, 3, 3, 3]], dtype=np.uint8)
    rate = np.array([[48, 1, 1, 168, 1, 1, 1, 144]])
    keep = f.grades(state, rate, 192, False, rng("fixture"))
    assert np.array_equal(np.bincount(state[keep], minlength=8), [1, 0, 0, 7, 0, 0, 0, 3])


def test_power_floor():
    assert int(f.POWER.max())*8 < 2**63
    for d in (0, 1, 1981, 2502, 2503, 2504, f.LIMIT):
        assert f.POWER[d] == (f.UNIT*64**d)//65**d
    assert (6*184+1)*8/f.UNIT < 1.3e-13


def test_simulation_control_paths():
    for b, n in ((176, 19), (184, 16)):
        assert len(f.cohort(b)[0]) == n
        for arm in f.ARMS:
            batch = f.simulate(arm, b, 17, rng("paths", arm, b))
            stats = f.outcomes(batch, b, arm)
            assert 0 < stats["mass"] < 1 and 0 <= stats["lead"] <= 1
            batch["hist"][0, 0, 1, 0] += 1
            with pytest.raises(ArithmeticError):
                f.outcomes(batch, b, arm)
