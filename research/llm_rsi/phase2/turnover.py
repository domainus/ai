"""Unbiased independent-retest estimates from paired attempts. No model or oracle access."""

import argparse
from fractions import Fraction as F
from functools import lru_cache
from math import comb, inf, nextafter
from pathlib import Path

import numpy as np

from . import gates
from .runtime import sha, write

PRICES = tuple(F(1, 2**i) for i in range(6, 0, -1))+(F(3, 4), F(7, 8))
ARMS = ("initial", "recent/5", "late/5", "sft/5")
K = (1, 4, 16, 64)


@lru_cache(maxsize=65536)
def products(m, k, a, b, c):
    """Conditional probabilities of two hits using same indices or disjoint indices."""
    if not (1 <= k <= m//2 and 0 <= c <= min(a, b) and a+b-c <= m):
        raise ValueError("incompatible hit counts")
    one = comb(m, k)
    pairs = one*comb(m-k, k)
    base = 1-F(comb(m-a, k)+comb(m-b, k), one)
    same = base+F(comb(m-a-b+c, k), one)
    both_miss = sum(comb(b-c, j)*comb(m-a-b+c, k-j)*comb(m-b-k+j, k)
                    for j in range(max(0, k-m+a+b-c), min(k, b-c)+1) if m-b-k+j >= k)
    return same, base+F(both_miss, pairs)


def coincidence(first, second, k):
    if (first.dtype != bool or second.dtype != bool or first.shape != second.shape
            or first.ndim != 2 or not len(first)):
        raise ValueError("paired indicators")
    counts = zip(first.sum(1).tolist(), second.sum(1).tolist(), (first & second).sum(1).tolist(),
                 strict=True)
    both = [products(first.shape[1], k, *row) for row in counts]
    return tuple(sum(values)/len(first) for values in zip(*both, strict=True))


def marginal(data, k):
    m = data.shape[1]
    return 1-F(sum(comb(m-i, k) for i in data.sum(1).tolist()), len(data)*comb(m, k))


def turnover(old, new, k):
    start, end = marginal(old, k), marginal(new, k)
    same, independent = coincidence(old, new, k)
    a, b = (coincidence(x, x, k)[1] for x in (old, new))
    return dict(start=start, end=end, paired_gain=end-same, paired_loss=start-same,
                independent_gain=end-independent, independent_loss=start-independent,
                old_self_loss=start-a, new_self_loss=end-b, squared_shift=a+b-2*independent)


def moments(initial, early, other, k):
    union = early | other
    def split(fn):
        x, y = fn(early), fn(other)
        return x-y, 2*fn(union)-x-y
    total = split(lambda a: marginal(a, k))
    seen = split(lambda a: coincidence(initial, a, k)[1])
    novel = tuple(t-s for t, s in zip(total, seen, strict=True))
    return dict(total=total, retained=seen, new=novel)


@lru_cache(maxsize=len(PRICES))
def prices(rate):
    # ln_upper(1+r) includes a geometric remainder bound. Remove it for the lower sum.
    t = rate/(2+rate)
    gain = 2*sum(t**(2*i+1)/(2*i+1) for i in range(32))
    return gain, -gates.ln_upper(1/(1-rate))


def outward(lo):
    number = float(lo)
    return number if number <= lo else nextafter(number, -inf)


def interval(d, s, blocks):
    if not abs(d) <= s <= 1 or type(blocks) is not int or blocks < 1:
        raise ValueError("block moments")
    fee = 14*gates.ln_upper(F(2))/blocks
    def lower(z):
        best = F(-1)
        for rate in PRICES:
            up, down = prices(rate)
            candidate = ((s+z)*up/2+(s-z)*down/2-fee)/rate
            best = max(best, candidate)
        return best
    lo, hi = lower(d), -lower(-d)
    return dict(mean=float(d), disagreement=float(s), blocks=blocks, lower=outward(lo), upper=-outward(-hi),
                positive=lo > 0, nonpositive=hi <= 0, empty=lo > hi)


def calculate(names, hits):
    if len(set(names)) != len(names) or hits.dtype != bool or hits.shape != (16, len(names), 96, 128):
        raise ValueError("attempt layout")
    def cell(key):
        return hits[:, names.index(key)].reshape(-1, 128)
    initial, early = cell("initial"), cell("early/5")
    changes, effects = {}, {}
    for k in K:
        for g in range(1, 6):
            a = initial if g == 1 else cell(f"early/{g-1}")
            r = turnover(a, cell(f"early/{g}"), k)
            changes[f"step{g}/pass{k}"] = {key: float(v) for key, v in r.items()}
        for other in ARMS:
            for kind, (d, s) in moments(initial, early, cell(other), k).items():
                n = len(initial)*(128//(k if kind == "total" else 2*k))
                effects[f"{other}/{kind}/pass{k}"] = interval(d, s, n)
    targets = [effects["recent/5/retained/pass64"], effects["initial/new/pass64"]]
    if len(effects) != 48:
        raise ArithmeticError("supplement roster")
    if any(a["empty"] for a in effects.values()):
        outcome = "EMPTY_INTERVAL"
    elif all(a["positive"] for a in targets):
        outcome = "SUPPORTED"
    elif any(a["nonpositive"] for a in targets):
        outcome = "CONTRADICTED"
    else:
        outcome = "INSUFFICIENT_RESOLUTION"
    return dict(visits=changes, effects=effects, prediction=outcome)


def read_table(root):
    import json
    hashes = json.loads((root/"manifest.json").read_bytes())
    for key in ("schema.json", "tables.npz"):
        if sha(root/key) != hashes[key]:
            raise ValueError("changed release")
    names = json.loads((root/"schema.json").read_bytes())["cell"]
    with np.load(root/"tables.npz", allow_pickle=False) as f:
        hits = np.unpackbits(f["packed"], axis=-1).astype(bool)
        if not np.array_equal(hits.sum(-1), f["solutions"]):
            raise ValueError("different success counts")
    return dict(source=sha(root/"manifest.json"), **calculate(names, hits))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tables", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    write(args.output, read_table(args.tables))
    print("retest summary", sha(args.output))
