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


def test_feasible_first_visit_can_merge_modes_when_cover_is_rounded():
    edge = evidence.prior(np.array([7], np.uint8))
    initial = np.ones_like(edge)
    p = evidence.student("cover", edge, initial, 0)
    rows = np.repeat(np.arange(8), design.BATCH)
    law = evidence.policy("cover", edge, initial, p, 1)
    actions, _ = forecast.sample("spread", law[rows], np.random.default_rng(37))
    # These suggestions come from the uniform component for every possible truth.
    z = np.repeat([3, 4, 3, 4, 1, 2, 6, 7, 5], [13, 13, 13, 13, 26, 26, 26, 25, 25])
    after, records = evidence.update("cover", 1, initial, rows, actions,
                                     actions == z[:, None], law[rows].argmax(1))
    assert records["complete"].all() and (records["cell"].sum(1) == 1).all()
    state = evidence.student("cover", edge, after, 1)
    assert state[2, 3:5].tolist() == [133431275, 133431276]
    next_law = evidence.policy("cover", edge, after, state, 2)
    assert np.array_equal(next_law, recount.corrected(state))
    assert next_law[2, 3:5].tolist() == [50331648, 50331648]
    assert state[2].argmax() == 4 and next_law[2].argmax() == 3


def test_history_strides_cannot_drop_evidence():
    w = np.ones((3, 8, 8), dtype=object, order="F")
    x = np.arange(8)[None, :]
    after, _ = evidence.update("shield", 1, w, np.array([1]), x, x == 2, np.array([3]))
    assert (w == 1).all()
    assert after[0, 1, 2] == 3 and (after != 1).sum() == 1


def test_visible_labels_must_extend_to_a_bijection():
    table = synthetic()
    table[3, 2] = table[3, 1]
    with pytest.raises(ValueError, match="distinct visible"):
        forecast.simulate("shield", np.array([3], np.uint8), np.random.default_rng(19), table)
    with pytest.raises(ValueError, match="distinct visible"):
        forecast.outcomes(record("joint"), "joint", table)
