"""Synthetic equality channels. All path blocks are outside the registered forecast."""

from dataclasses import replace

import numpy as np
import pytest

from research.llm_rsi.width import design, evidence, forecast, recount, routing


@pytest.mark.parametrize("arm", design.FORECAST)
def test_blind_reconstruction(arm):
    key, n = 32770, 3
    data = forecast.simulate(arm, key, n)
    values = forecast.outcomes(data, arm, key, n)
    assert values.shape == (n, 8) and ((0 <= values) & (values <= 1)).all()
    if arm == "separate":
        assert (values[:, 1:3] == 1/8).all() and not values[:, 3].any()
    for name in ("actions_2", "favorite_1", "coin_3", "passed_2", "kept_1", "post_1", "width_1"):
        changed = data[name].copy()
        changed.flat[0] = 1 if changed.flat[0] == 0 else 0
        with pytest.raises(ValueError, match="forecast"):
            forecast.outcomes({**data, name: changed}, arm, key, n)


def step(arm, g, post, guess, w, truth):
    q, act, mass = routing.sample(arm, g, post, guess, np.random.default_rng(100+g), log_mass=True)
    hit, coins = evidence.judge(arm, g, q, act, truth[q.rows], guess, np.random.default_rng(200+g))
    after, bits = evidence.update(arm, g, w, q, act, hit)
    updated = evidence.student(arm, guess, after, g)
    assert (mass.argmax(1) == q.h).all() and (mass[q.index, act] > 0).all()
    assert np.allclose(mass.sum(1), 1., rtol=0, atol=3e-16)
    assert (q.rows % 8 != 0).all() and np.array_equal(q.rows[q.index], np.repeat(
        np.arange(len(post)), np.tile(design.SLOTS, len(guess))))
    return q, act, mass, hit, after, bits | coins, updated


@pytest.mark.parametrize("arm", design.FORECAST)
def test_pathwise_equivariance(arm):
    random = np.random.default_rng(129)
    n = 4
    guess = routing.orders(random, n)
    perm = routing.orders(random, n)
    truth = np.tile(design.LABEL, n)
    index = np.arange(n)[:, None]
    alt_guess = perm[index, guess]
    changed = perm.ravel().copy()
    truth[::8] = changed[::8] = 255
    w, u = evidence.initial(n), evidence.initial(n)
    p, b = (evidence.student(arm, order, w, 0) for order in (guess, alt_guess))
    for g in range(1, 7):
        q, a, m, hit, w, data, p = step(arm, g, p, guess, w, truth)
        r, x, l, scores, u, record, b = step(arm, g, b, alt_guess, u, changed)
        assert np.array_equal(q.widths, r.widths)
        assert np.array_equal(perm[q.rows//8, q.h], r.h)
        assert np.array_equal(perm[q.rows[q.index]//8, a], x)
        assert np.array_equal(np.take_along_axis(l, perm[q.rows//8], axis=1), m)
        assert np.array_equal(hit, scores)
        for name in ("coin", "kept", "event", "hit"):
            assert np.array_equal(data[name], record[name])
        assert np.array_equal(np.take_along_axis(b, perm.repeat(8, axis=0), axis=1), p)
        assert np.array_equal(np.take_along_axis(u, perm[:, None], axis=2), w)


def test_telemetry_and_singleton_counterfactual():
    singleton = {}
    for arm in ("switch", "pair", "triple", "wide", "adaptive", "static", "rotor",
                "solo", "nominal", "perfect"):
        guess = routing.orders(np.random.default_rng(120), 1)
        w = evidence.initial(1)
        post = evidence.student(arm, guess, w, 0)
        truth = np.arange(8, dtype=np.uint8)
        truth[0] = 255
        if arm == "nominal":
            truth[1:] = np.roll(truth[1:], 3)
        for g in range(1, 7):
            q, act, mass, passed, after, bits, updated = step(arm, g, post, guess, w, truth)
            row, size, start, h, actions, law = recount.shuffled(
                arm, g, post, guess, np.random.default_rng(100+g), mass=True)
            assert np.array_equal(act, actions) and np.array_equal(q.h, h)
            assert np.allclose(law, mass, rtol=0, atol=3e-16)
            log, scores, off, cell = recount.grades(
                arm, g, guess, truth, row, size, start, h, actions, np.random.default_rng(200+g))
            assert all(np.array_equal(log[k], v) for k, v in bits.items())
            recalculated = recount.multiply(arm, g, w, row, log["kept"], off, cell)
            assert np.array_equal(recalculated, after)
            assert np.array_equal(updated, recount.tickets(arm, g, recalculated, guess))
            if arm == "solo":
                assert np.array_equal(passed, np.where(act == q.h, bits["coin"] >= 9*2520,
                                                       bits["coin"] < 3*2520))
                assert (updated == 2**25*g*g).all()
                singleton[g] = act, passed
            if arm == "nominal":
                assert np.array_equal(act, singleton[g][0]) and np.array_equal(passed, singleton[g][1])
            if arm == "switch":
                assert len(size) == (208 if g <= 2 else 720)
            if arm == "perfect":
                assert (passed == (truth[q.rows[q.index]] == act)).all()
                assert "coin" not in log
            w, post = after, updated


def test_disallow_empty_invalid_ambiguous_or_ungraded():
    guess = np.arange(8, dtype=np.uint8)[None]
    weight = evidence.initial(1)
    p = evidence.student("pair", guess, weight, 0)
    q, act, _ = routing.sample("pair", 1, p, guess, np.random.default_rng(999))
    with pytest.raises(ValueError, match="unexposed"):
        replace(q, rows=np.zeros_like(q.rows))
    with pytest.raises(ValueError, match="unexposed"):
        replace(q, widths=q.widths-2)
    with pytest.raises(ValueError, match="inconsistent equality"):
        evidence.observe(q, act, np.ones_like(act, bool))
    with pytest.raises(ValueError, match="flat proposal"):
        evidence.observe(q, act.astype(float), np.ones_like(act, bool))
    with pytest.raises(ValueError, match="permutations"):
        routing.priority(np.zeros_like(guess))
    with pytest.raises(ValueError, match="unknown visit"):
        routing.sample("pair", 7, p, guess, np.random.default_rng(2))
    with pytest.raises(ValueError, match="unknown visit"):
        routing.sample("absent", 1, p, guess, np.random.default_rng(2))


def test_update_respects_strides():
    # Two operators ensure flattening the first two non-contiguous axes needs a copy.
    guess = np.tile(np.arange(8, dtype=np.uint8), (2, 1))
    w = evidence.initial(2)
    p = evidence.student("triple", guess, w, 0)
    q, a, _ = routing.sample("triple", 1, p, guess, np.random.default_rng(0))
    scores = a == 2
    after = evidence.update("triple", 1, w, q, a, scores)[0]
    assert (after != 1).any()
    assert np.array_equal(evidence.update("triple", 1, np.asfortranarray(w), q, a, scores)[0], after)


def test_nonidentity_readout_and_unequal_calls():
    truth = np.array([[3, 2, 1, 0, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0]], np.uint8)
    base = np.full((2, 8, 8), 1 << 25, np.int64)
    post = base*36
    post[0, 0, [0, 3]] += np.array([-1, 1])*(1 << 25)*18
    post[1, 2, [0, 5]] += np.array([-1, 1])*(1 << 25)*18
    counts = np.array([[500, 250, 1000], [100, 300, 4000]])
    x, y = forecast.measurements(base, post, truth, counts)
    assert x[3] == 1 and y[3] == 0
    assert np.allclose(x, [1/8, 1/8, 3/16, 1, 1-(13/16)**64, .5, .25, 1000/8640])
    assert np.allclose(y, [1/8+1/112, 1/8, 1/8, 0, 1-(7/8)**64, .025, .075, 4000/8640])
