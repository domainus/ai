"""Exploratory runs on random artificial permutations, independent of the task generator."""

import numpy as np

from ..censored.evidence import grid
from ..censored.routing import sample
from .matching import matching
from .cover import cover

N = 8
BATCH = np.array([0, 26, 26, 26, 26, 26, 25, 25])


def simulate(key, n=256, seed=171207, v=30):
    rng = np.random.default_rng(seed)
    truth = rng.permuted(np.tile(np.arange(N), (n, 1)), axis=1)
    rows = np.repeat(np.arange(n*N), np.tile(BATCH, n))
    true = truth.ravel()[rows]
    cells = np.arange(N)
    initial = np.broadcast_to(1+3*np.eye(N, dtype=int), (n, N, N)).astype(object)
    single = matching(initial)
    history = np.full((n, N, N), 1, dtype=object)
    proposal = grid(single.reshape(-1, N), 0)
    post = proposal
    route = "iid" if key.startswith("iid") else "reveal" if key.startswith("reveal") else "spread"
    curve = []
    for g in range(1, 7):
        c = 4+v*(g-1)
        mode = post.argmax(1)
        active = post.reshape(n, N, N)
        if key in ("shield", "separate", "pass", "repeat"):
            fav = (active+active[:, :1]).argmin(-1).ravel()
        elif key == "low":
            fav = post.argmin(-1)
        elif key == "blank":
            fav = np.repeat(active[:, 0].argmax(1), N)
        elif key == "static":
            fav = proposal.argmax(1)
        else:
            fav = mode
        law = (7+8*(fav[:, None]==cells))*(2**22)
        if key == "cover":
            law = cover(post)
        if key in ("joint", "iid", "reveal", "iid_gate", "reveal_gate"):
            law = post
        result, _ = sample("same" if key == "repeat" else route, law[rows], rng, permute=False)
        h = law.argmax(1)[rows]
        coin = rng.integers(10+c, size=len(rows))
        z = np.where(coin < 8, coin, np.where(coin < 10, true, h))
        hit = (z[:, None] == result).any(1)
        present = np.zeros(result.shape, dtype=bool)
        np.put_along_axis(present, result, True, axis=1)
        complete = present.sum(1) >= 7
        mask = np.where(hit[:, None], z[:, None] == cells, ~present)
        factor = mask.sum(1)+c*mask[np.arange(len(rows)), h]
        kept = hit if key.startswith("pass") else complete if "gate" in key else np.ones(len(hit), bool)
        np.multiply.at(history.reshape(-1, N), rows, np.where(kept[:, None], factor[:, None]+2*mask, 1))
        common = np.gcd.reduce(history, axis=2, keepdims=True)
        history //= common
        local = grid((single*history).reshape(-1, N), g)
        post = local if key.startswith("separate") else grid(matching(initial*history).reshape(-1, N), g)
        if key in ("shield","separate","pass","low","blank","static","confirm","cover"):
            assert complete.all()
        marginal = post.reshape(n, N, N)/(2**28*g*g)
        good = np.take_along_axis(marginal, truth[:, :, None], axis=2)[:, :, 0]
        curve.append([good[:, 1:].mean(), good[:, 0].mean(), (marginal[:, 0].argmax(1)==truth[:, 0]).mean(),
                      (good[:, 0] < .01).mean(), (1-(1-good[:, 0])**64).mean(), complete.mean(),
                      hit.mean(), marginal[:, 0].max(1).mean()])
    return np.array(curve)


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    for arm in ("shield", "confirm", "separate", "pass", "low", "blank", "static", "cover", "joint",
                "repeat", "iid_gate", "reveal_gate"):
        data = simulate(arm)
        print(arm, data[:, 1], data[-1], data[:, 5].mean())
