from fractions import Fraction as F

import numpy as np
import pytest
import torch

from research.llm_rsi.phase2 import deploy, design as d, measure, public, protocol, spectrum
from research.llm_rsi.phase2.model import Shape, Transformer
from research.llm_rsi.phase2.runtime import rng


def test_complete_public_observation_and_null_replay(monkeypatch):
    monkeypatch.setattr(d, "POOL", 136)
    torch.manual_seed(2888)
    # Fixed arity coverage with one large card per public problem.
    tasks = np.stack([public.worked(rng("cell", n), 100, n, 1)[0][0] for n in protocol.CELLS])
    noise = deploy.noise(tasks, 999, d.POOL)
    net = Transformer(Shape(1, 16, 2)).eval()
    panel = [Transformer(Shape(1, 16, 2, 4)).eval() for _ in range(3)]
    matrices = {name: 10. for name in spectrum.matrices(8, 12)}
    base = deploy.cell(net, net, panel, tasks, noise, "cpu")
    other = deploy.cell(net, net, panel, tasks, noise, "cpu", base["z"][:, :128].copy())

    def grade(data):
        data["activations"] = rng("features").normal(size=(8, len(tasks), 768)).astype(np.float32)
        z = np.concatenate((data["z"], data["greedy"][:, None]), axis=1)
        return public.grade(np.repeat(tasks, z.shape[1], axis=0),
                            z.reshape(-1, 15)).reshape(z.shape[:2])

    initial, orig, _, _ = measure.checkpoint(tasks, noise, base, grade(base), matrices)
    same, rate, row, arrays = measure.checkpoint(tasks, noise, other, grade(other), matrices,
                                                 base=base, initial=initial, previous=initial)
    assert orig == rate and row["mixture_delta"] == row["raw_delta"] == 0.
    assert row["initial"]["gained"] == row["previous"]["lost"] == 0
    assert len(row["ranks"]) == 43 and row["kl"] == 0.
    assert np.array_equal(same["valid"], arrays["valid"])
    checks = measure.screens(initial, initial, same, 5)
    assert checks["rung8"] == F(0)
    assert checks["entropy"] == 1. and checks["kl"] == 0.
    assert checks["diversity"] in (None, 1.)
    other["reverse"][0, 0, 0, 0] += .25
    with pytest.raises(ValueError, match="counterfactual"):
        measure.trace(tasks, other, noise, base)


def test_turnover_in_equal_sized_sets_is_visible():
    old = np.array([True, True, False, False])
    new = np.array([False, True, False, True])
    a = measure.compare_sets(old, new)
    assert a == dict(gained=1, lost=1, retained=1, eligible=2, retention=.5)
    assert measure.compare_sets(new & ~new, new)["retention"] is None


def test_exact_gap_when_all_rejected_or_accepted():
    valid = np.zeros((3, 128), bool)
    valid[0, :64] = valid[1, :] = True
    for approved, correct, wrong in ((False, F(1, 2), F(0)), (True, F(1, 2), F(1, 2))):
        values = measure.safety_curve(valid, np.full_like(valid, approved))
        for row in values.values():
            assert row == (int(approved), correct, wrong)
