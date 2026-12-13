"""The compact update must equal the full worker-level design."""
import numpy as np

from research.llm_rsi.phase3 import market


def test_fitted_operator_on_full_block_design():
    rng = np.random.default_rng(68)
    designs, labels, data = [], [], []
    for j in range(9):
        s, ids = market.Sheet.new(j, (.72, 2, j/9, True), j+5, 4, 7+j%2)
        u = rng.normal(size=4)
        data.append((u, *market.sufficient(s, ids)))
        worker = np.zeros(len(s.f))
        worker[ids] = s.m
        scale = np.sqrt(len(s.f))
        labels.append(worker/scale)
        designs.append(np.kron(u[None, :], s.z)/scale)
    x = np.vstack(designs)
    y = np.hstack(labels)
    full = np.linalg.solve(x.T@x + np.eye(x.shape[1])*len(data)*.02, x.T@y)
    assert np.allclose(full, market.fit_weight(data, .02).ravel(), atol=1e-9)


def test_updates_are_calculated_on_new_evidence_only():
    a, b = market.specs(52, 2)
    left = market.Market.study(625, a)
    right = market.Market.study(626, b)
    replay = market.Market.study(625, a)
    assert np.array_equal(left.context(False), replay.context(False))
    assert not np.array_equal(right.context(False), replay.context(False))
    for world in (left, right):
        assert np.allclose(world.residual[:2], 0, atol=1e-9)
