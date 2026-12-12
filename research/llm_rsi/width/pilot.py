"""Exploratory width pilot. Uniform synthetic permutations, identity guesses, no neural model."""

import numpy as np

from research.llm_rsi.censored.evidence import grid
from research.llm_rsi.permutation.matching import matching


def simulate(arm, n=256, seed=181204, v=150):
    rng = np.random.default_rng(seed)
    y = np.arange(8)
    truth = rng.permuted(np.tile(y, (n, 1)), axis=1)
    counts = np.array([0, 216, 216, 216, 216, 192, 192, 192])
    width = {"solo": 1, "naive": 1, "triple": 3, "wide": 8}.get(arm, 2)
    rows = np.repeat(np.arange(n*8), np.tile(counts//width, n))
    true = truth.ravel()[rows]
    length = len(rows)
    ii = np.arange(length)
    initial = np.broadcast_to(1+3*np.eye(8, dtype=int), (n, 8, 8)).astype(object)
    history = np.ones((n*8, 8), dtype=object)
    start = grid(matching(initial).reshape(-1, 8), 0)
    post = start
    curve = []
    for g in range(1, 7):
        c = 20+v*(g-1)
        active = start if arm in ("static", "naive", "solo") else post
        first = active.argmax(1)
        omitted = active[np.arange(0, n*8, 8)].repeat(8, 0)
        other = np.where(y == first[:, None], -1, omitted).argmax(1)
        h = np.where((y == first[:, None]) | (y == other[:, None]), 10**12, active+omitted).argmin(1)
        a, w, h = first[rows], other[rows], h[rows]
        if arm == "rotor" or (arm == "scan" and g == 1):
            a, w, h = rng.permuted(np.tile(y, (length, 1)), axis=1)[:, :3].T
        if arm == "draw" or (arm == "draw1" and g == 1):
            a = (rng.random(length)[:, None] * active[0].sum() >= active[rows].cumsum(1)).sum(1)
            z = np.where(y == a[:, None], 0, omitted[rows])
            w = (rng.random(length)[:, None]*z.sum(1, keepdims=True) >= z.cumsum(1)).sum(1)
            h = np.where((y == a[:, None]) | (y == w[:, None]), 10**12, active[rows]+omitted[rows]).argmin(1)
        if width == 8:
            submitted = np.tile(y, (length, 1))
        if width == 3:
            submitted = np.column_stack([h, a, w])
        if width == 2:
            d = rng.integers(3, size=length)
            submitted = np.column_stack([np.where(d == 0, a, h), np.where(d == 1, a, w)])
        if width == 1:
            h = (a+1) % 8
            submitted = np.where(rng.integers(2, size=length) == 0, a, h)[:, None]
        rest = rng.integers(64*g*g, size=length) == 0
        submitted[rest] = h[rest, None]
        present = np.zeros((length, 8), bool)
        np.put_along_axis(present, submitted, True, axis=1)
        eligible = np.where(present[ii, h, None], y != h[:, None], present)
        ell = eligible.sum(1)
        mult = np.where(eligible[ii, true], 840, 840+1680//ell)
        coin = rng.integers(840*(10+c), size=length)
        base = coin//mult
        z = np.where(base < 8, base, np.where(base < 10, true, h))
        passed = present[ii, z]
        obs = np.where(passed[:, None], z[:, None] == y, ~present)
        if arm == "naive":
            fac = obs.sum(1)[:, None]+c*obs[ii, h, None]+2*obs
        else:
            fac = (obs.sum(1)[:, None]+2*obs)*(ell[:, None]+2*(~eligible))
            fac[obs[ii, h]] = 1
        np.multiply.at(history, rows, fac)
        history //= np.gcd.reduce(history, axis=1, keepdims=True)
        post = grid(matching(initial*history.reshape(n, 8, 8)).reshape(-1, 8), g)
        marginal = post.reshape(n, 8, 8)/(2**28*g*g)
        good = np.take_along_axis(marginal, truth[:, :, None], axis=2)[:, :, 0]
        curve.append([good[:, 1:].mean(), good[:, 0].mean(),
                      (marginal[:, 0].argmax(1)==truth[:, 0]).mean(),
                      (good[:, 0]<.01).mean(), (1-(1-good[:, 0])**64).mean(), passed.mean()])
    return np.array(curve)


if __name__ == "__main__":
    for name in ("pair", "scan", "draw", "draw1", "rotor", "triple", "wide", "static", "solo", "naive"):
        print(name, np.round(simulate(name), 5), flush=True)
