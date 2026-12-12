"""Read public evidence only. Reconstruct the decisions without training or an evaluator."""

from hashlib import sha256

import numpy as np

from ..dependence.panels import BAD, CUTS, GOOD, panel
from ..metrics import grade_counts
from ..policy import rng
from ..prepare import require
from ..records import load
from .design import ARMS, K, LOCAL, SEEDS, SFT, WHOLE, exploration


def truth():
    table = np.empty((8, 8), np.uint8)
    for j in range(8):
        row = [sha256(f"domainus-rsi-c5/{j}/{s}".encode()).hexdigest() for s in range(8)]
        for x in range(8):
            table[j, x] = (x+j+1) % 8 if j < 3 else sum(v < row[x] for v in row)
    return table


TABLE = truth()


def labels(data, prefix=""):
    ops, starts, target = (data[prefix+k] for k in ("ops", "starts", "target"))
    current = starts
    for t in range(5):
        current = TABLE[ops[..., t], current]
        require(np.array_equal(target[..., t] % 8, current), "wrong public label")


def verify_sample(data, seed, g, eta):
    logits, mass = data["first_logits"].astype(float), data["first_mass"]
    weights = np.exp(logits-logits.max(-1, keepdims=True))
    model = weights/weights.sum(-1, keepdims=True)
    require(np.max(np.abs(model-mass)) < 3e-14 and (mass >= 0).all() and
            (mass.sum(-1) == 1).all(), "proposal mass inconsistent with logged logits")
    stream = rng("c5-sample", seed, g)
    switch = stream.integers(2, size=7200, dtype=np.uint8).reshape(900, 8) < 2*eta
    choice = stream.integers(16, size=7200, dtype=np.uint8).reshape(900, 8)
    require(np.array_equal(switch, data["explore"]) and np.array_equal(choice, data["uniform"]),
            "unreproducible exploration")
    uniforms = stream.random((16, 10, 450))[:, 0, :].reshape(900, 8)
    sample = (uniforms[..., None] >= mass.cumsum(-1)).sum(-1)
    draw = np.where(switch, choice, sample)
    require(np.array_equal(draw, data["tokens"][..., 0]), "first proposal mismatch")
    index = (*np.indices(draw.shape), draw)
    logp = np.log((1-eta)*mass[index]+eta/16)
    require(np.array_equal(data["behavior_first_logp"], logp) and
            np.max(np.abs(data["logp"][..., 0]-np.log(model[index]))) < 1e-12, "log probability")


def verify_cell(data, stats):
    arm, g = stats["arm"], stats["g"]
    ops, x, marked = data["ops"], data["starts"], data["designated"]
    require(marked.sum() == 480 and (ops[marked, 0] == g+2).all() and
            np.bincount(x[marked], minlength=8).tolist() == [60]*8 and
            (ops[~marked, 0] >= 3).all() and (ops[~marked, 0] < max(g+2, 4)).all() and
            (ops[:, 1:5] < 3).all() and (data["lengths"] == 5).all(), "challenge inputs")
    verify_sample(data, stats["seed"], g, exploration(arm))
    labels(data, "anchor_")
    target = data["tokens"] % 8
    valid = np.ones((900, 8), bool)
    for t in range(1 if arm in LOCAL else 5):
        x = TABLE[ops[:, t], x]
        valid &= target[..., t] == x[:, None]
    require(np.array_equal(data["valid"], valid), "public validity")
    scores = valid
    if arm != "perfect":
        middle, top = data["middle"], data["top"]
        k = np.unpackbits(middle, axis=-1, count=195).sum(-1)
        require(not (middle & top).any() and np.isin(k[valid], list(GOOD)).all() and
                np.isin(k[~valid], list(BAD)).all(), "inadmissible panel")
        rebuilt = panel(valid, stats["previous"], rng("c5-judge", stats["seed"], g))
        for key, expected in rebuilt.items():
            require(np.array_equal(data[key], expected), f"unreproducible panel {key}")
        scores = data["coin"] < CUTS[k]
        prefix = np.unpackbits(middle, axis=-1, count=195).cumsum(axis=-1, dtype=np.uint8)
        low = CUTS[prefix]
        high = CUTS[prefix+np.arange(194, -1, -1, dtype=np.uint8)]
        coin = data["coin"][..., None]
        earliest = ((coin < low) | (coin >= high)).argmax(-1)+1
        require(np.array_equal(earliest, data["first_decision"]), "earliest decisive prefix")
    idx = scores.argmax(-1)
    passed = scores.any(-1)
    mask = passed[:, None] & (np.arange(10) < (5 if arm in WHOLE else 1))
    require(np.array_equal(data["scores"], scores) and np.array_equal(data["selected"], idx)
            and np.array_equal(data["learn"], mask), "decision replay")
    require(stats["proposal"] == grade_counts(valid, scores) and
            stats["selected"] == grade_counts(valid[np.arange(900), idx], passed), "confusion counts")


def run(training):
    total = 0
    for seed in SEEDS:
        base = training / str(seed)
        with np.load(base/"warm.npz", allow_pickle=False) as data:
            labels(data)
        for arm in ARMS:
            for g in range(1, K+1):
                root = base/arm
                with np.load(root/f"examples_{g}.npz", allow_pickle=False) as data:
                    if arm in SFT:
                        labels(data)
                    else:
                        verify_cell(data, load(root/f"train_{g}.json"))
                        total += 7200
    print(f"Reconstructed {total} public proposals, first draws, scores, winners and CE masks.")
