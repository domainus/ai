"""Public forecast kernels on artificial seven-of-eight permutation rows."""

import numpy as np
import pytest

from research.llm_rsi.permutation import design, evidence, forecast, recount


def synthetic():
    x = (np.arange(8)*3+np.arange(8)[:, None]) % 8
    x[:, 0] = 255
    return x.astype(np.uint8)


def record(arm):
    ops = np.array([3, 4, 7], np.uint8)
    return forecast.simulate(arm, ops, np.random.default_rng(211), synthetic())


def test_registered_scope_and_all_synthetic_forecasts():
    assert len(design.ARMS) == 20 and len(design.FORECAST) == 13
    assert len(design.CONTROLS) == 23 and 30+5*len(design.CONTROLS) == design.FAMILY
    for arm in design.FORECAST:
        data = record(arm)
        out = forecast.outcomes(data, arm, synthetic())
        assert out.shape == (3, 6) and (out >= 0).all() and (out <= 1).all()
        if arm == "separate":
            assert np.array_equal(data["timeline"][:, -1, 0].argmax(1), [4, 5, 0])
        if arm in design.BALANCED:
            assert (out[:, 4] == 1).all()


def test_tampered_sets_trajectory_and_coin():
    for key in ("timeline", "coins", "masks"):
        data = record("shield")
        data[key].flat[0] = 1 if key != "coins" else 190
        with pytest.raises((ValueError, RuntimeError)):
            forecast.outcomes(data, "shield", synthetic())


def test_exact_matching_from_visible_feedback():
    ops = np.array([3, 6])
    edge = evidence.prior(ops)
    exposed = np.flatnonzero(np.arange(16) % 8)
    actions = np.tile(np.arange(8), (len(exposed), 1))
    y = synthetic()[ops].ravel()[exposed]
    counts, info = evidence.update("perfect", 1, np.ones_like(edge), exposed,
                                   actions, actions == y[:, None], actions[:, 0])
    assert info["kept"].all() and (counts[:, 0] == 1).all()
    p = evidence.student("perfect", edge, counts, 1)
    assert np.array_equal(p, recount.tickets(edge, counts, 1))
    assert np.array_equal(p.argmax(1)[::8], ops)
    exposed[0] = 0
    with pytest.raises(ValueError, match="ungraded"):
        evidence.update("perfect", 1, counts, exposed, actions, actions == y[:, None], actions[:, 0])


def test_posterior_replay_large_integer_and_tv_correction():
    rng = np.random.default_rng(216)
    edge = evidence.prior(np.array([5, 7]))
    weights = rng.integers(1, 10000, size=edge.shape).astype(object)**58
    x = evidence.student("shield", edge, weights, 6)
    assert np.array_equal(x, recount.tickets(edge, weights, 6))
    assert np.array_equal(evidence.cover(x), recount.corrected(x))
    with pytest.raises(ValueError):
        evidence.student("unknown", edge, weights, 6)
