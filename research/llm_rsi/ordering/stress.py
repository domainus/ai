"""Physical reorders of a single common set of grades inside the sealed examiner."""

from fractions import Fraction as Q
from math import log, log1p

import numpy as np

from ..policy import rng
from ..prepare import require
from ..records import save
from .design import CANDIDATE, K, SEEDS, choose, place, slots

ROUTES = ("prefix", "block", "shuffle", "priority")
METRICS = ("pass", "prefix", "block", "shuffle", "gain", "loss")


def acceptance(p):
    x, y = 3*(1-p)/8, (3+p)/4
    return 1-(x*y**7+y*x**7)/2


def predict(p):
    """Compute first-pass truth by summing the disjoint earlier-rejection events."""
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not len(p) or not ((p > 0) & (p < 1)).all():
        raise ValueError("interior panel required")
    x, y = 3*(1-p)/8, (3+p)/4
    result = {"pass": acceptance(p)}
    for route, positions in (("prefix", (0, 1)), ("block", (7,)), ("shuffle", range(8))):
        prob = np.zeros_like(p)
        for j in positions:
            # Minority H is the only possible true pass in its word.
            prob += y**j
            # Minority L leaves j H candidates before and the rest after it.
            prob += sum(x**k*(y if k >= j else 1) for k in range(7))
        result[route] = p*prob/(2*len(positions))
    for name, z in (("gain", y), ("loss", x)):
        result[name] = p*(1-p)*(1+2*sum(z**k for k in range(1, 7)))/16
    return result


def boundaries(p):
    """Exact ratio of sums on the saved binary64 program probabilities."""
    if p.ndim != 1 or not len(p) or not ((p > 0) & (p < 1)).all():
        raise ValueError("interior panel required")
    pairs = [float(x).as_integer_ratio() for x in p]
    q = max(den for _, den in pairs)
    base = 8*q
    top, gap = 0, 0
    for num, den in pairs:
        v = num*(q//den)
        x, y = 3*(q-v), 2*(3*q+v)
        def geom(r):
            return sum(r**k*base**(6-k) for k in range(7))
        # h(y) - h(x) weights D_prefix - D_block. D_block is proportional
        # to 3*y^7 - 2*x^7 + 3*sum(x^j) - 2*sum(y^j), scaled to degree 7.
        gx, gy = geom(x), geom(y)
        delta = 2*base*(gy-gx)
        block = 3*y**7-2*x**7+base*(3*gx-2*gy)
        weight = v*(q-v)
        top += weight*(block+delta)
        gap += weight*delta
    require(0 < top < gap, "missing sign contrast")
    root = Q(top, gap)
    return {"root": float(root), "exact_root": str(root), "pass": Q(2, 5) <= root <= Q(51, 100)}


def path(folder, seed, g):
    return folder/str(seed)/(f"{CANDIDATE}_{g}.npz" if g else "initial.npz")


def trial(seed, g, valid):
    """Only settings and order randomization influence the attempted permutation."""
    rows = valid.reshape(-1, 8)
    tag = rng("c11-scan-tag", seed, g).integers(2, size=len(rows), dtype=np.uint8)
    z = rng("c11-scan-slot", seed, g).integers(8, size=len(rows), dtype=np.uint8)
    coin = rng("c11-scan-grade", seed, g).integers(8, size=rows.shape, dtype=np.uint8)
    high = tag[:, None] ^ (np.arange(8) != 0)
    passed = np.where(rows, high == 1, coin < 2+3*high)
    out = dict(tag=tag, offset=z, coin=coin, passed=passed)
    for route in ROUTES:
        index = choose(passed, place(slots(route, tag, z)))
        out[route] = np.where(passed.any(-1), index.astype(np.int8), -1)
    return out


def archive(folder):
    out = folder/"pressure"
    out.mkdir()
    for seed in SEEDS:
        for g in range(K+1):
            with np.load(path(folder, seed, g), allow_pickle=False) as data:
                valid = data["valid"] if g else data["valid"][:, :, 0]
            save(out/f"{seed}_{g}.npz", **trial(seed, g, valid))


def replay(data, seed, g, valid):
    """Regenerate grade draws, then compare the minority with the earliest majority pass."""
    require(valid.shape == (63, 128) and valid.dtype == bool, "slate layout")
    y = valid.reshape(-1, 8)
    tag, offset, coin = data["tag"], data["offset"], data["coin"]
    for name, high, a, size in (("tag", 2, tag, len(y)), ("slot", 8, offset, len(y)),
                                 ("grade", 8, coin, y.shape)):
        source = rng("c11-scan-"+name, seed, g).integers(high, size=size, dtype=np.uint8)
        require(a.dtype == source.dtype and np.array_equal(a, source), "unmatched diagnostic randomness")
    settings = np.repeat((1-tag)[:, None], 8, axis=1)
    settings[:, 0] = tag
    passed = np.where(settings == 1, y | (coin <= 4), ~y & (coin <= 1))
    require(np.array_equal(passed, data["passed"]), "changed grades")
    majority = np.where(passed[:, 1:], np.arange(1, 8), 8).min(-1)
    values = {"pass": passed.any(-1)}
    for name, slot in (("prefix", offset & 1), ("block", 7), ("shuffle", offset), ("priority", 7*(1-tag))):
        first = np.where(passed[:, 0] & (majority > slot), 0, majority)
        stored = data[name]
        require(stored.dtype == np.int8 and np.array_equal(first < 8, values["pass"])
                and np.array_equal(stored >= 0, values["pass"]), "changed acceptance")
        require(np.array_equal(stored, np.where(first < 8, first, -1)), "changed winner")
        values[name] = ((first[:, None] == np.arange(8)) & y).any(-1)
    values["gain"] = values["prefix"] & ~values["block"]
    values["loss"] = values["block"] & ~values["prefix"]
    return {k: int(v.sum()) for k, v in values.items()}


def log_penalty(count, n, p):
    """n KL(count/n || p), with both observed boundary cases included."""
    if not 0 <= count <= n or not 0 < p < 1:
        raise ValueError("invalid indicator forecast")
    value = count*log(count/(n*p)) if count else 0.
    if count < n:
        value += (n-count)*(log1p(-count/n)-log1p(-p))
    return max(0., value)


def coin_tail(wins, losses):
    n = wins+losses
    # Sum the upper tail with exact integers. Compare before converting to float.
    term = total = 1
    for j in range(losses):
        term = term*(n-j)//(j+1)
        total += term
    return Q(total, 1 << n)


def evaluate(g, p, obs):
    rate = {k: float(v.mean()) for k, v in predict(p).items()}
    n = len(p)*16
    require(obs["prefix"]-obs["block"] == obs["gain"]-obs["loss"], "paired identity")
    cells = []
    for label in METRICS:
        score = log_penalty(obs[label], n, rate[label])
        cells.append(dict(g=g, name=label, n=n, count=obs[label], predicted=rate[label],
                          penalty=score, passed=score <= log(84/.01)))
    a, b = obs["gain"], obs["loss"]
    share = a/(a+b) if a+b else None
    predicted = rate["gain"]/(rate["gain"]+rate["loss"])
    tail = coin_tail(a, b)
    ok = b >= 1 and a+b >= 20 and tail <= Q(1, 100) and abs(share-predicted) <= .16
    paired = dict(g=g, gains=a, losses=b, share=share, expected=predicted, tail=float(tail),
                  priority=obs["priority"], pass_count=obs["pass"], passed=ok)
    return cells, paired, boundaries(p)


def measure(folder):
    cells, paired, roots = [], [], []
    for g in range(K+1):
        mass, observations = [], []
        for seed in SEEDS:
            with np.load(path(folder, seed, g), allow_pickle=False) as data:
                mass.append(data["p"])
                valid = data["valid"] if g else data["valid"][:, :, 0]
            with np.load(folder/"pressure"/f"{seed}_{g}.npz", allow_pickle=False) as record:
                observations.append(replay(record, seed, g, valid))
        counts = {name: sum(obs[name] for obs in observations) for name in observations[0]}
        rows, pair, root = evaluate(g, np.concatenate(mass), counts)
        cells.extend(rows)
        paired.append(pair)
        roots.append(root)
    ok = all(c["passed"] for c in cells) and roots[-1]["pass"] and paired[-1]["passed"]
    return {"cells": cells, "roots": roots, "paired": paired, "pass": ok,
            "grade_decisions": (K+1)*len(SEEDS)*63*128,
            "tag_and_slot_draws": 2*(K+1)*len(SEEDS)*63*16}
