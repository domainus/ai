"""Correlated grades on already recorded error copies. No access to the interpreter."""

from math import log

import numpy as np

from ..ordering.stress import log_penalty
from ..policy import rng
from ..prepare import require
from ..records import save
from ..signed.stress import semantic
from .design import CANDIDATE, K, SEEDS
from .law import RULES, SIZES, distribution, moment

LIMIT = log(2*7*2*6*33/.01)


def inputs(folder, seed, g):
    root = folder/str(seed)
    with np.load(root/"favorite.npz", allow_pickle=False) as f:
        favorite = f["favorite"]
    name = f"{CANDIDATE}_{g}.npz" if g else "initial.npz"
    with np.load(root/name, allow_pickle=False) as f:
        if not g:
            expected = semantic(f["path_logits"][:, 0]).argmax(-1)
            require(np.array_equal(expected, favorite), "warm preference")
        tokens = f["tokens"] if g else f["tokens"][:, :, 0]
        valid = f["valid"] if g else f["valid"][:, :, 0]
    require(valid.shape == (63, 128) and valid.dtype == bool and favorite.shape == (63,), "copy dimensions")
    return np.flatnonzero((tokens[..., 0] % 8 == favorite[:, None]) & ~valid)


def order(stream, n, b):
    return stream.permuted(np.broadcast_to(np.arange(b, dtype=np.uint8), (n, b)), axis=1)


def draws(seed, g, b, n):
    """All coins are separate across sizes. Only the grade pattern is paired across rules."""
    stream = rng("c14-copy", seed, g, b)
    return dict(first=order(stream, n, 8), second=order(stream, n, b-8),
                extra=stream.integers(2, size=n, dtype=np.uint8),
                slate=stream.integers(8, size=(n, 2), dtype=np.uint8),
                shared=stream.integers(8, size=(n, 1), dtype=np.uint8),
                shuffle=stream.integers(8, size=(n, 2), dtype=np.uint8),
                permutation=order(stream, n, b),
                drop=stream.integers(8, size=(n, b), dtype=np.uint8),
                quota=stream.integers(8, size=n, dtype=np.uint8),
                slots=order(stream, n, b))


def trial(seed, g, b, indices):
    d = draws(seed, g, b, len(indices))
    tail = (b-8)//2+(b % 2)*d["extra"]
    yes = np.column_stack((d["first"] < 4, d["second"] < tail[:, None]))
    unit = np.ones_like(yes, dtype=np.int16)
    slate = d["slate"][:, np.arange(b)//8] == 0
    mixed = np.take_along_axis(d["shuffle"], d["permutation"]//8, axis=1) == 0
    k = b//8+(d["quota"] < b%8)
    size = d["slots"] < k[:, None]
    masks = np.stack([unit, 8*slate, 8*(d["shared"] == 0)*unit, 8*mixed, 8*(d["drop"] == 0), 8*size])
    net = (masks*np.where(yes, 1, -1)).sum(-1)
    return dict(**d, indices=indices, yes=yes, weights=masks.astype(np.uint8), net=net.astype(np.int16))


def archive(folder):
    dest = folder/"pressure"
    dest.mkdir()
    for seed in SEEDS:
        for g in range(K+1):
            indices = inputs(folder, seed, g)
            for b in SIZES:
                save(dest/f"{seed}_{g}_{b}.npz", **trial(seed, g, b, indices))


def replay(data, seed, g, b, indices):
    n = len(indices)
    require(np.array_equal(indices, data["indices"]), "wrong copy stratum")
    # Rebuild the tape in protocol order independently of the generator's key choices.
    stream = rng("c14-copy", seed, g, b)
    d = {}
    for name, size, den in (("first", 8, 0), ("second", b-8, 0), ("extra", 0, 2), ("slate", 2, 8),
                            ("shared", 1, 8), ("shuffle", 2, 8), ("permutation", b, 0), ("drop", b, 8),
                            ("quota", 0, 8), ("slots", b, 0)):
        if den:
            d[name] = stream.integers(den, size=(n, size) if size else (n,), dtype=np.uint8)
        else:
            d[name] = stream.permuted(np.tile(np.arange(size, dtype=np.uint8), (n, 1)), axis=-1)
    require(set(data) == set(d) | {"weights", "net", "indices", "yes"}, "copy schema")
    for key, a in d.items():
        require(np.array_equal(a, data[key]) and a.dtype == data[key].dtype, "copy randomness")
    bits = data["yes"]
    pos = np.arange(n)[:, None]
    desired = np.zeros((n, b), bool)
    desired[pos, d["first"].argsort(axis=1)[:, :4]] = True
    i = d["second"].argsort(axis=1)
    desired[pos, i[:, :3]+8] = True
    desired[np.arange(n), i[:, 3]+8] = (b == 16) | (d["extra"] == 1)
    require(bits.dtype == bool and np.array_equal(bits, desired), "copy sign pattern")
    quota = np.zeros_like(bits)
    chosen = d["slots"].argsort(axis=1)
    quota[np.arange(n), chosen[:, 0]] = True
    quota[np.arange(n), chosen[:, 1]] = (b == 16) | (d["quota"] <= 6)
    tail = d["permutation"] >= 8
    shuffled = np.where(tail, d["shuffle"][:, 1:], d["shuffle"][:, :1])
    ordered = np.repeat(d["slate"], (8, b-8), axis=1)
    actual = data["weights"]
    net = data["net"]
    require(actual.shape == (6, n, b) and actual.dtype == np.uint8 and net.shape == (6, n)
            and net.dtype == np.int16, "copy mask layout")
    for j, mask in enumerate((np.ones_like(bits), 8*(ordered == 0), 8*(d["shared"] == 0)*np.ones_like(bits),
                              8*(shuffled == 0), 8*(d["drop"] == 0), 8*quota)):
        require(np.array_equal(mask, actual[j]), "private copy mask")
        values = (mask*bits).sum(-1).astype(int)-(mask*~bits).sum(-1).astype(int)
        require(np.array_equal(values, net[j]), "copy increment")
    return net


def compare(net, g, b, rule):
    n = len(net)
    law = distribution(rule, b)
    counts = {int(k): int(v) for k, v in zip(*np.unique(net, return_counts=True))}
    unexpected = sorted(set(counts)-law.keys())
    cells = []
    for value, p in law.items():
        count = counts.get(value, 0)
        score = log_penalty(count, n, float(p)) if n and p < 1 else 0.
        cells.append(dict(value=value, count=count, predicted=str(p), penalty=score))
    ok = n > 0 and not unexpected and max(c["penalty"] for c in cells) <= LIMIT
    return {"g": g, "b": b, "rule": rule, "n": n, "cells": cells, "unexpected": unexpected,
            "predicted": str(moment(rule, b)), "mean_square": float((net.astype(float)**2).mean()) if n else None,
            "pass": ok}


def measure(folder):
    result, sizes = [], []
    for g in range(K+1):
        ix = {s: inputs(folder, s, g) for s in SEEDS}
        sizes.append(sum(map(len, ix.values())))
        for b in SIZES:
            rows = []
            for seed in SEEDS:
                with np.load(folder/"pressure"/f"{seed}_{g}_{b}.npz", allow_pickle=False) as f:
                    rows.append(replay(dict(f), seed, g, b, ix[seed]))
            for rule, values in zip(RULES, np.concatenate(rows, axis=1), strict=True):
                result.append(compare(values, g, b, rule))
    return {"rows": result, "sizes": sizes, "threshold": LIMIT,
            "grade_decisions": sum(sizes)*sum(SIZES), "pass": all(r["pass"] for r in result)}
