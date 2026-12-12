"""Correlated grades on already recorded error copies. No access to the interpreter."""

from math import log

import numpy as np

from ..ordering.stress import log_penalty
from ..policy import rng
from ..prepare import require
from ..records import save
from ..signed.stress import semantic
from .design import CANDIDATE, K, SEEDS
from .law import RULES, SIZES, distribution
from .credit import draw
from .decode import intervals
from ..parity.stress import order

LIMIT = log(2*7*2*3*33/.01)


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


def trial(seed, g, b, indices):
    n = len(indices)
    stream = rng("c15-copy", seed, g, b)
    first, second = order(stream, n, 8), order(stream, n, b-8)
    extra = stream.integers(2, size=n, dtype=np.uint8)
    tail = (b-8)//2+(b % 2)*extra
    yes = np.column_stack((first < 4, second < tail[:, None]))
    passes = yes.sum(1)
    tickets, orders, masks = [], [], []
    for rule in RULES:
        private = rng("c15-copy-lottery", seed, g, b, rule)
        y, coin = draw(rule, passes, b-passes, private)
        keys = order(private, n, b)
        before = keys[:, None, :] < keys[:, :, None]
        rank = (before & (yes[:, None, :] == yes[:, :, None])).sum(-1)
        change = (rank < np.abs(y[:, None]))*np.sign(y[:, None])
        masks.append(1+np.where(yes, change, -change))
        tickets.append(coin)
        orders.append(keys)
    w = np.asarray(masks, np.uint8)
    net = (w*np.where(yes, 1, -1)).sum(-1)
    return dict(indices=indices, first=first, second=second, extra=extra, yes=yes,
                coin=np.stack(tickets), order=np.stack(orders), weights=w, net=net.astype(np.int16))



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
    require(set(data) == {"indices", "first", "second", "extra", "yes", "coin", "order", "weights", "net"},
            "copy schema")
    require(np.array_equal(indices, data["indices"]), "wrong copy stratum")
    stream = rng("c15-copy", seed, g, b)
    for name, size in (("first", 8), ("second", b-8)):
        keys = stream.permuted(np.tile(np.arange(size, dtype=np.uint8), (n, 1)), axis=-1)
        require(np.array_equal(keys, data[name]) and data[name].dtype == np.uint8, "copy grade order")
    extra = stream.integers(2, size=n, dtype=np.uint8)
    require(np.array_equal(extra, data["extra"]) and data["extra"].dtype == np.uint8, "copy grade draw")
    yes = np.zeros((n, b), bool)
    rows = np.arange(n)[:, None]
    yes[rows, data["first"].argsort(axis=1)[:, :4]] = True
    i = data["second"].argsort(axis=1)
    yes[rows, i[:, :3]+8] = True
    yes[np.arange(n), i[:, 3]+8] = (b == 16) | (extra == 1)
    require(data["yes"].dtype == bool and np.array_equal(data["yes"], yes), "copy sign pattern")
    for key, dims, dtype in (("coin", (3, n), np.int64), ("order", (3, n, b), np.uint8),
                             ("weights", (3, n, b), np.uint8), ("net", (3, n), np.int16)):
        require(data[key].shape == dims and data[key].dtype == dtype, "private copy layout")
    passes = yes.sum(1)
    for j, rule in enumerate(("down", "symmetric", "up")):
        private = rng("c15-copy-lottery", seed, g, b, rule)
        levels = {k: intervals(k, b-k, rule == "symmetric") for k in (7, 8) if k >= b//2}
        high = np.array([levels[k][0] for k in passes], dtype=np.int64)
        tickets = private.integers(high)
        keys = private.permuted(np.tile(np.arange(b, dtype=np.uint8), (n, 1)), axis=-1)
        require(np.array_equal(tickets, data["coin"][j]) and np.array_equal(keys, data["order"][j]),
                "private copy randomness")
        delta = np.zeros(n, np.int64)
        for k, (_, cuts) in levels.items():
            mask = passes == k
            ends, values = zip(*cuts)
            delta[mask] = np.take(values, np.searchsorted(ends, tickets[mask], side="right"))
        if rule == "up":
            delta *= -1
        sorted_bits = np.take_along_axis(yes, keys.argsort(1), axis=1)
        ranks = np.where(sorted_bits, sorted_bits.cumsum(1), (~sorted_bits).cumsum(1))
        chosen = np.take_along_axis(ranks, keys, axis=1) <= np.abs(delta[:, None])
        expected = 1+chosen*np.where(yes, 1, -1)*np.sign(delta[:, None])
        require(np.array_equal(expected, data["weights"][j]), "private copy weights")
        require(np.array_equal(data["net"][j], 2*(passes+delta)-b), "copy increment")
    return data["net"]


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
            "predicted": [str(sum(x**k*p for x, p in law.items())) for k in (1, 2, 3)],
            "observed": [float((net.astype(float)**k).mean()) for k in (1, 2, 3)] if n else None,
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
    thirds = [row["observed"][2] for row in result if row["b"] == 16 and row["g"] == 0 and row["n"]]
    ordered = len(thirds) == 3 and thirds[0] < thirds[1] < thirds[2]
    return {"rows": result, "sizes": sizes, "threshold": LIMIT, "warm_order": ordered,
            "grade_decisions": sum(sizes)*sum(SIZES), "pass": ordered and all(r["pass"] for r in result)}
