"""Independently recover every suggestion, posterior, routing choice and actual bit pattern."""

import numpy as np
import torch

from ..censored.decode import invert
from ..policy import rng
from ..prepare import require
from . import recount

LABELS = np.arange(8)
EDGE = recount.edges(np.arange(3, 8))


def start():
    return np.ones_like(EDGE)


def tickets(history, g, arm):
    return recount.tickets(EDGE, history, 0 if arm == "gradient" else g, separate=arm == "separate")


def route(arm, g):
    if arm in ("gradient", "frozen") and g > 1:
        return "native"
    return {"iid_gate": "iid", "local_gate": "iid", "repeat": "same",
            "reveal_gate": "reveal"}.get(arm, "spread")


def decode(data, law, rows, seed, g, arm):
    """Rebuild coins, permutation and labels including the unused fill draws."""
    y, digits, slots = invert(rng("c17-ticket", seed, g), route(arm, g), law, rows-24)
    require(np.array_equal(digits, data["digits"]) and np.array_equal(slots, data["slots"]),
            "route coins or order")
    return law[rows-24]/law.sum(1)[0], y


def signals(data, stats, ids, history, truth):
    """Test the eight hypothetical suggestions separately against the archived bits."""
    seed, arm, g = stats["seed"], stats["arm"], stats["g"]
    before = tickets(history, g-1, arm)
    require(np.array_equal(data["first"], before), "wrong previous tickets")
    law = recount.law(arm, g, before, EDGE, history)
    if route(arm, g) == "native":
        raw = torch.from_numpy(data["first_logits"][:, 0]).double()
        lp = torch.logaddexp(raw[:, :8], raw[:, 8:]).log_softmax(-1)
        h = np.exp(lp.numpy()).argmax(1)
    else:
        h = law.argmax(1)[ids-24]
    x = data["tokens"][..., 0] % 8
    require(np.array_equal(data["favorite"], h), "favorite")
    c = 4+(g-1)*30
    if arm == "perfect":
        require("coin" not in data and stats["grade_draws"] == 0, "noisy perfect")
        z = truth
    else:
        coin = rng("c17-grade", seed, g).integers(c+10, size=900, dtype=np.uint8)
        require(stats["grade_draws"] == 900 and data["coin"].dtype == np.uint8
                and np.array_equal(coin, data["coin"]), "suggestion coin")
        z = coin.copy()
        z[coin >= 8] = truth[coin >= 8]
        z[coin >= 10] = h[coin >= 10]
    y = z[:, None] == x
    possible = ((x[:, :, None] == LABELS) == y[:, :, None]).all(1)
    full = (np.diff(np.sort(x), axis=1) != 0).sum(1) >= 6
    keep = np.full(900, arm != "gradient")
    if arm == "pass":
        keep = y.any(1)
    if arm in ("iid_gate", "local_gate", "reveal_gate"):
        keep = full
    for key, value in (("scores", y), ("cell", possible), ("complete", full), ("kept", keep)):
        require(data[key].dtype == bool and np.array_equal(data[key], value), key+" disagrees")
    require(stats["retained"] == keep.sum() and stats["complete"] == full.sum(), "retention count")
    # likelihood[k,i,j] counts suggestion j under hypothetical truth i for list k
    if arm == "perfect":
        factor = possible.astype(int)
    else:
        likelihood = 1+2*np.eye(8, dtype=int)[None]+c*(h[:, None, None] == LABELS)
        factor = (likelihood*possible[:, None]).sum(2)
    after = history.copy()
    for i in range(40):
        f = factor[keep & (ids == 24+i)]
        after[i//8, i % 8] *= f.prod(0, dtype=object)
    require((after[:, 0] == 1).all(), "unexposed row was queried")
    after //= np.gcd.reduce(after, axis=2, keepdims=True)
    expected = tickets(after, g, arm)
    require(data["updated"].dtype == data["first"].dtype == np.int64 and
            np.array_equal(expected, data["updated"]), "censored update")
    return y, after, law
