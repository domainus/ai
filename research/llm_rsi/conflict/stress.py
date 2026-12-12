"""An auxiliary search test on samples already graded inside the sealed exam."""

from fractions import Fraction
from math import log, sqrt

import numpy as np

from ..policy import rng
from ..prepare import require
from ..records import save
from .design import CANDIDATE, K, SEEDS

WIDTHS = (2, 8, 32)
ROUTES = ("alternate", "shared", "fresh")


def predict(p, route, n):
    """Unconditional pass, correct first pass and excess over p on accepted slates."""
    p = np.asarray(p, dtype=np.float64)
    if route not in ROUTES or not 1 <= n <= 64 or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("invalid probability, route or width")
    x, y = 3*(1-p)/8, (7+p)/8
    if route == "fresh":
        x = y = (x+y)/2
    left = right = np.ones_like(p)
    g = np.zeros_like(p)
    for _ in range(n):
        g += (left+right)/16 if route == "fresh" else (3*left-right)/16
        left, right = left*x, right*y
        if route == "alternate":
            left, right = right, left
    f = 1-(left+right)/2
    d = p*(1-p)*g
    return f, p*f+d, d


def path(folder, seed, g):
    return folder/str(seed)/(f"{CANDIDATE}_{g}.npz" if g else "initial.npz")


def trial(seed, g, n, valid):
    """Reuse the coin and tag draws across routes. Always draw all grades."""
    y = valid.reshape(63, -1, n)
    tag = rng("c10-scan-tag", seed, g, n).integers(2, size=y.shape, dtype=np.uint8)
    coin = rng("c10-scan-coin", seed, g, n).integers(8, size=y.shape, dtype=np.uint8)
    out = {"tag": tag, "coin": coin}
    for route in ROUTES:
        high = tag if route == "fresh" else np.broadcast_to(tag[..., :1], y.shape)
        if route == "alternate":
            high = high ^ (np.arange(n) % 2 == 1)
        marks = np.where(y, high == 1, coin < 1+4*high)
        out[route] = np.where(marks.any(-1), marks.argmax(-1), -1).astype(np.int8)
    return out


def archive(folder):
    out = folder/"pressure"
    out.mkdir()
    for seed in SEEDS:
        for g in range(K+1):
            with np.load(path(folder, seed, g), allow_pickle=False) as data:
                valid = data["valid"] if g else data["valid"][:, :, 0]
            save(out/f"{seed}_{g}.npz", **{k+str(n): v for n in WIDTHS
                                          for k, v in trial(seed, g, n, valid).items()})


def replay(data, seed, g, n, valid):
    """Reconstruct marks using first-match masks with no sentinel indexing."""
    y = valid.reshape(63, -1, n)
    tag, coin = data["tag"+str(n)], data["coin"+str(n)]
    for name, high, a in (("tag", 2, tag), ("coin", 8, coin)):
        source = rng("c10-scan-"+name, seed, g, n).integers(high, size=y.shape, dtype=np.uint8)
        require(a.dtype == source.dtype and np.array_equal(a, source), "unmatched diagnostic randomness")
    marks = {}
    for route in ROUTES:
        high = tag.astype(bool)
        if route != "fresh":
            high[..., 1:] = high[..., :1]
        if route == "alternate":
            high[..., 1::2] = ~high[..., 1::2]
        passed = (high & y) | (~y & ((coin == 0) | (high & (coin < 5))))
        chosen = passed & (np.cumsum(passed, axis=-1) == 1)
        index = (chosen*np.arange(1, n+1)).sum(-1)-1
        require(np.array_equal(index, data[route+str(n)]), "unmatched first-pass index")
        marks[route] = np.stack((chosen.any(-1), (chosen & y).any(-1)))
    return marks


def boundaries(p):
    """Exact pooled signs for the binary64 path probabilities as recorded."""
    if p.ndim != 1 or not len(p) or not ((p > 0) & (p < 1)).all():
        raise ValueError("interior probabilities required")
    pairs = [float(x).as_integer_ratio() for x in p]
    q = max(b for _, b in pairs)  # All denominators are powers of two.
    base = 8*q
    numerator = [0]*8
    alt = 0
    for k, b in pairs:
        u = k*(q//b)
        weight = u*(q-u)
        x, y = 3*(q-u), 7*q+u
        xp = yp = 1
        for j in range(8):
            numerator[j] += weight*(3*xp-yp)
            xp *= x
            yp *= y
        # Group consecutive pairs for the alternating schedule.
        alt += weight*(2*base+3*y-x)*sum((x*y)**j*base**(6-2*j) for j in range(4))
    for j in range(1, 8):
        numerator[j] += base*numerator[j-1]
    first = next((j+1 for j, d in enumerate(numerator) if d < 0), None)
    denom = 16*q*q*len(p)
    drift = [v/(denom*base**j) for j, v in enumerate(numerator)]
    require(alt > 0 > numerator[-1], "missing interior support")
    root = Fraction(alt, alt-numerator[-1])
    return {"shared": drift, "alternate": alt/(denom*base**7), "root": float(root),
            "exact_root": str(root), "first": first,
            "pass": first in (4, 5, 6, 7) and Fraction(7, 10) <= root <= Fraction(91, 100)}


def cell(g, route, n, p, observations):
    f, t, d = predict(p, route, n)
    admitted, right = observations
    size = right.size
    require(right.shape == (len(p), 128//n), "unmatched pressure groups")
    radius = sqrt(log(252/.01)/(2*size))
    baseline = sum(Fraction(float(x))*int(k) for x, k in zip(p, admitted.sum(-1), strict=True))
    diff = (int(right.sum())-baseline)/size
    return dict(g=g, route=route, width=n, size=size, radius=radius,
                accepted=int(admitted.sum()), correct=int(right.sum()), observed=float(diff),
                exact_d=str(diff),
                expected_f=float(f.mean()), expected_t=float(t.mean()), predicted=float(d.mean()),
                passed=bool(max(abs(f.mean()-admitted.mean()), abs(t.mean()-right.mean())) <= radius))


def measure(folder):
    cells, roots = [], []
    for g in range(K+1):
        mass, decisions = [], {(a, n): [] for a in ROUTES for n in WIDTHS}
        for seed in SEEDS:
            with np.load(path(folder, seed, g), allow_pickle=False) as data:
                mass.append(data["p"])
                valid = data["valid"] if g else data["valid"][:, :, 0]
            with np.load(folder/"pressure"/f"{seed}_{g}.npz", allow_pickle=False) as record:
                for n in WIDTHS:
                    for route, marks in replay(record, seed, g, n, valid).items():
                        decisions[route, n].append(marks)
        p = np.concatenate(mass)
        roots.append(boundaries(p))
        for (route, n), chunks in decisions.items():
            cells.append(cell(g, route, n, p, np.concatenate(chunks, axis=1)))
    pooled = {}
    for route, sign in (("alternate", 1), ("shared", -1)):
        for n in (8, 32):
            rows = [r for r in cells if r["route"] == route and r["width"] == n]
            value = sum(Fraction(r["exact_d"]) for r in rows)/len(rows)
            pooled[route+str(n)] = {"measured": float(value), "expected": sum(r["predicted"] for r in rows)/len(rows),
                                    "pass": sign*value > 0}
    ok = all(c["passed"] for c in cells) and roots[-1]["pass"] and all(x["pass"] for x in pooled.values())
    return {"cells": cells, "roots": roots, "pooled": pooled, "pass": ok,
            "grade_decisions": sum(c["size"]*c["width"] for c in cells)}
