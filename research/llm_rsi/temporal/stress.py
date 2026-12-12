"""Paired rotation diagnostics on already scored slates. No access to the interpreter."""

from math import log

import numpy as np

from ..ordering.stress import log_penalty
from ..policy import rng
from ..prepare import require
from ..records import save
from .design import CANDIDATE, K, SEEDS
from ..signed.stress import LEVELS, evaluate, gap, semantic
from .law import EARLY, joint


def inputs(folder, seed, g):
    root = folder/str(seed)
    with np.load(root/"favorite.npz", allow_pickle=False) as f:
        favorite, matched = f["favorite"], f["matched"]
    name = f"{CANDIDATE}_{g}.npz" if g else "initial.npz"
    with np.load(root/name, allow_pickle=False) as f:
        tokens = f["tokens"][:, :, 0] if not g else f["tokens"]
        valid = f["valid"][:, :, 0] if not g else f["valid"]
        p = f["p"]
        logits = f["path_logits"][:, 0]
        aliases = f["aliases"][:, 0]
    require(favorite.shape == matched.shape == (len(p),) and matched.dtype == bool and
            valid.shape == (len(p), 128) and valid.dtype == bool, "stress dimensions")
    prob = semantic(logits)
    if not g:
        require(np.array_equal(prob.argmax(-1), favorite), "warm preference")
    # A repeated pair of logits need not identify the target uniquely. Retain the
    # logged equality bit and check it against both aliases and all valid samples.
    q = np.exp(logits-logits.max(-1, keepdims=True))
    pair = (q/q.sum(-1, keepdims=True)).reshape(len(p), 2, 8)
    possible = np.all(np.isclose(pair, aliases[:, :, None], rtol=1e-12, atol=0.), axis=1)
    ok = (np.arange(8) == favorite[:, None]) == matched[:, None]
    residue = tokens[..., 0] % 8
    require((possible & ok).any(-1).all() and
            (matched[:, None] == (residue == favorite[:, None]))[valid].all(), "warm truth bit")
    h = prob[np.arange(len(p)), favorite]-matched*p
    return residue, valid, favorite, p, h


def trial(seed, g, residue, valid, favorite):
    u = rng("c13-aux-activate", seed, g).integers(7, size=valid.shape, dtype=np.uint8)
    r = rng("c13-aux-shift", seed, g).integers(8, size=valid.shape, dtype=np.uint8)
    coin = rng("c13-aux-coin", seed, g).integers(32, size=valid.shape, dtype=np.uint8)
    tests = {}
    for j in LEVELS:
        shifted = (residue+np.where(u < j, r, 0)) % 8
        high = shifted == favorite[:, None]
        passed = coin < np.where(valid, 28, np.where(high, 25, 1))
        tests[f"passed_{j}"] = passed
        tests[f"winner_{j}"] = passed.reshape(len(valid), 2, 64).argmax(-1)
    shape = (6, *valid.shape)
    a = rng("c13-order-activate", seed, g).integers(7, size=shape, dtype=np.uint8)
    d = rng("c13-order-shift", seed, g).integers(8, size=shape, dtype=np.uint8)
    v = rng("c13-order-coin", seed, g).integers(32, size=shape, dtype=np.uint8)
    shown = (residue+np.where(a < np.array(EARLY)[:, None, None], d, 0)) % 8
    paired = v < np.where(valid, 28, np.where(shown == favorite[:, None], 25, 1))
    return dict(activation=u, shift=r, coin=coin, **tests, order_activate=a,
                order_shift=d, order_coin=v, order_passed=paired)


def archive(folder):
    dest = folder/"pressure"
    dest.mkdir()
    for seed in SEEDS:
        for g in range(K+1):
            x, valid, favorite, _, _ = inputs(folder, seed, g)
            save(dest/f"{seed}_{g}.npz", **trial(seed, g, x, valid, favorite))


def replay(data, seed, g, residue, valid, favorite, p, h):
    for name, den in (("activate", 7), ("shift", 8), ("coin", 32)):
        wanted = rng("c13-aux-"+name, seed, g).integers(den, size=valid.shape, dtype=np.uint8)
        require(np.array_equal(wanted, data["activation" if name == "activate" else name]),
                "presentation randomness")
    marks = {}
    against = ~valid & (residue == favorite[:, None])
    for j in LEVELS:
        # Original residues requiring this shift are the modular inverse image of the favorite.
        needed = (favorite[:, None].astype(int)-residue) % 8
        hit = np.where(data["activation"] >= j, needed == 0, needed == data["shift"])
        passed = np.where(valid, data["coin"] <= 27, (data["coin"] == 0) | (hit & (data["coin"] <= 24)))
        require(np.array_equal(passed, data[f"passed_{j}"]), "pressure grades")
        scores = passed.reshape(-1, 64)
        winner = np.where(scores, np.arange(64), 64).argmin(-1)
        require(np.array_equal(winner, data[f"winner_{j}"].ravel()), "pressure winner")
        returned = valid.reshape(-1, 64)[np.arange(len(scores)), winner]
        accepted = scores.any(-1)
        marks[j] = dict(n=int(against.sum()), count=int(passed[against].sum()),
                        groups=len(returned), fp=int((accepted & ~returned).sum()),
                        fn=int((~accepted & returned).sum()), expected=float(gap(p, h, j).mean()))
    for name, den in (("activate", 7), ("shift", 8), ("coin", 32)):
        want = rng("c13-order-"+name, seed, g).integers(den, size=(6, *valid.shape), dtype=np.uint8)
        require(np.array_equal(want, data["order_"+name]), "paired randomness")
    bits = data["order_passed"]
    require(bits.dtype == bool and bits.shape == (6, *valid.shape), "paired shape")
    needed = (favorite[:, None].astype(int)-residue) % 8
    for t, level in enumerate((7, 7, 4, 0, 0, 0)):
        rotated = data["order_activate"][t] < level
        high = needed == np.where(rotated, data["order_shift"][t], 0)
        coin = data["order_coin"][t]
        correct = np.where(valid, coin <= 27, (coin == 0) | (high & (coin <= 24)))
        require(np.array_equal(bits[t], correct), "paired grades")
    forward = np.cumsum(2*bits.astype(int)-1, axis=0)
    reverse = np.cumsum(2*bits[::-1].astype(int)-1, axis=0)
    require(np.array_equal(forward[-1], reverse[-1]), "terminal mismatch")
    index = 2*(forward.max(0) > 0)+(reverse.max(0) > 0)
    marks["paired"] = np.bincount(index[against], minlength=4).tolist()
    return marks


def paired(g, rows):
    prediction = joint()
    counts = np.sum([row["paired"] for row in rows], axis=0).tolist()
    n = sum(counts)
    require(n == sum(row[0]["n"] for row in rows), "paired stratum")
    result = []
    for cell, (count, num) in enumerate(zip(counts, prediction["numerators"], strict=True)):
        p = num/prediction["denominator"]
        penalty = log_penalty(count, n, p) if n else None
        result.append(dict(g=g, cell=cell, n=n, count=count, predicted=p, actual=count/n if n else None,
                           penalty=penalty, passed=bool(n and penalty <= log(56/.01))))
    return result


def measure(folder):
    cells, pairs = [], []
    for g in range(K+1):
        rows = []
        for seed in SEEDS:
            with np.load(folder/"pressure"/f"{seed}_{g}.npz", allow_pickle=False) as data:
                rows.append(replay(data, seed, g, *inputs(folder, seed, g)))
        cells.extend(evaluate(g, rows))
        pairs.extend(paired(g, rows))
    low, high = cells[1], cells[3]
    crossing = 2*low["count"] > low["n"] and 2*high["count"] < high["n"]
    delta = pairs[1]["count"]-pairs[2]["count"]
    warm = 20*delta > 7*pairs[0]["n"]
    count = (K+1)*len(SEEDS)*63*128
    return {"cells": cells, "crossing": crossing, "paired": pairs, "warm_pass": warm,
            "pass": crossing and warm and all(r["passed"] for r in cells+pairs),
            "grade_decisions": count*(len(LEVELS)+6), "independent_triples": count*7}
