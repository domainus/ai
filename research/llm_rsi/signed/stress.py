"""Paired rotation diagnostics on already scored slates. No access to the interpreter."""

from math import log

import numpy as np

from ..ordering.stress import log_penalty
from ..policy import rng
from ..prepare import require
from ..records import save
from .design import CANDIDATE, K, SEEDS

LEVELS = (0, 2, 3, 4, 7)


def semantic(logits):
    exp = np.exp(logits-logits.max(-1, keepdims=True))
    p = exp/exp.sum(-1, keepdims=True)
    return p[:, :8]+p[:, 8:]


def gap(p, h, level, width=64):
    """First pass minus returned truth. Return proposal zero on wholesale rejection."""
    if level not in LEVELS or type(width) is not int or width < 1:
        raise ValueError("invalid stress setting")
    require(np.all((0 <= p) & (p <= 1) & (h >= -1e-14) & (h+p <= 1+1e-14)), "invalid mass")
    rho = level/7
    b = ((25-21*rho)*h+(1+3*rho)*(1-p-h))/32
    z = 7*p/8+b
    reach = 1-z
    return b*(-np.expm1(width*np.log1p(-z)))/z - p*reach**(width-1)/8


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
    u = rng("c12-aux-activate", seed, g).integers(7, size=valid.shape, dtype=np.uint8)
    r = rng("c12-aux-shift", seed, g).integers(8, size=valid.shape, dtype=np.uint8)
    coin = rng("c12-aux-coin", seed, g).integers(32, size=valid.shape, dtype=np.uint8)
    tests = {}
    for j in LEVELS:
        shifted = (residue+np.where(u < j, r, 0)) % 8
        high = shifted == favorite[:, None]
        passed = coin < np.where(valid, 28, np.where(high, 25, 1))
        tests[f"passed_{j}"] = passed
        tests[f"winner_{j}"] = passed.reshape(len(valid), 2, 64).argmax(-1)
    return dict(activation=u, shift=r, coin=coin, **tests)


def archive(folder):
    dest = folder/"pressure"
    dest.mkdir()
    for seed in SEEDS:
        for g in range(K+1):
            x, valid, favorite, _, _ = inputs(folder, seed, g)
            save(dest/f"{seed}_{g}.npz", **trial(seed, g, x, valid, favorite))


def replay(data, seed, g, residue, valid, favorite, p, h):
    for name, den in (("activate", 7), ("shift", 8), ("coin", 32)):
        wanted = rng("c12-aux-"+name, seed, g).integers(den, size=valid.shape, dtype=np.uint8)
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
    return marks


def evaluate(g, rows):
    cells = []
    for j in LEVELS:
        n, count, groups, fp, fn = [sum(row[j][key] for row in rows)
                                    for key in ("n", "count", "groups", "fp", "fn")]
        predicted = (25-3*j)/32
        penalty = log_penalty(count, n, predicted) if n else None
        expected = float(np.mean([row[j]["expected"] for row in rows]))
        observed = (fp-fn)/groups
        cells.append(dict(g=g, level=j, n=n, count=count, predicted=predicted, actual=count/n if n else None,
                          penalty=penalty, passed=bool(n and penalty <= log(70/.01)),
                          expected_gap=expected, absolute_expected=abs(expected), groups=groups, fp=fp, fn=fn,
                          gap=observed, absolute_observed=abs(observed)))
    return cells


def measure(folder):
    cells = []
    for g in range(K+1):
        rows = []
        for seed in SEEDS:
            with np.load(folder/"pressure"/f"{seed}_{g}.npz", allow_pickle=False) as data:
                rows.append(replay(data, seed, g, *inputs(folder, seed, g)))
        cells.extend(evaluate(g, rows))
    low, high = cells[1], cells[3]
    crossing = 2*low["count"] > low["n"] and 2*high["count"] < high["n"]
    return {"cells": cells, "crossing": crossing, "pass": crossing and all(r["passed"] for r in cells),
            "grade_decisions": (K+1)*len(SEEDS)*63*128*len(LEVELS),
            "independent_triples": (K+1)*len(SEEDS)*63*128}
