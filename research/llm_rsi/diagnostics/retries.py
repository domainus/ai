"""Post-retirement retry budgets, using only hashed binary64 valid-path masses."""

import argparse
from itertools import accumulate, groupby
import json
from pathlib import Path

import numpy as np

from ..records import load, sha


def read(study, arms):
    if not all(name.isidentifier() for name in (study, *arms)):
        raise ValueError("use a local study name and registered arms")
    root = Path(__file__).resolve().parent.parent/study
    results = root/"results"
    receipt = load(results/"receipt.json")
    if (receipt["recheck"] != receipt["evaluation"] or receipt["summary"] != sha(results/"summary.json")
            or receipt["access"] != sha(root/"access.jsonl")
            or receipt["binding"]["freeze"] != sha(results/"freeze.json")
            or load(results/"freeze.json")["training"] != sha(results/"training.json")):
        raise ValueError("missing completed evidence chain")
    config = load(results/"training.json")["config"]
    folder, = (root/"artifacts").glob("c*/scored")
    data = {}
    for arm in arms:
        if arm not in config["arms"]:
            raise ValueError("requires a trained arm")
        paths = []
        for seed in config["seeds"]:
            name = f"{seed}/{arm}_{config['generations']}.npz"
            path = folder/name
            if sha(path) != receipt["files"][name]:
                raise ValueError("retired mass digest mismatch")
            with np.load(path, allow_pickle=False) as raw:
                p = raw["p"]
                if p.dtype != np.float64 or p.shape != (63,) or not ((p > 0) & (p < 1)).all():
                    raise ValueError("invalid probabilities")
                paths.append(p)
        data[arm] = np.stack(paths)
    return data, receipt["summary"]


def misses(x, y):
    """Use the EXACT real complement of each stored float, avoiding cancellation."""
    if len(x) != len(y) or not len(x):
        raise ValueError("require equally sized nonempty rows")
    ratios = [[float(p).as_integer_ratio() for p in sorted(row)] for row in (x, y)]
    den = max(d for row in ratios for _, d in row)
    rows = [[den-a*(den//b) for a, b in row] for row in ratios]
    if not all(0 < a < den for row in rows for a in row):
        raise ValueError("require interior masses")
    return *rows, den


def powers(m, k, bits=160):
    """Outward binary fixed-point power, m in [0, 2**bits]."""
    if not (0 <= m <= 1 << bits and type(k) is int and k >= 1):
        raise ValueError("power outside envelope")
    l = u = 1 << bits
    a = b = m
    while k:
        if k & 1:
            l, u = (l*a) >> bits, -((-u*b) >> bits)
        a, b = (a*a) >> bits, -((-b*b) >> bits)
        k >>= 1
    return l, u


def difference(x, y, den, k):
    """Enclose mean pass@k(x) minus pass@k(y) given descending exact misses."""
    bits = max(160, den.bit_length()-1)
    scale = 1 << bits
    intervals = []
    for row in (x, y):
        terms = [powers(v*(scale//den), k, bits) for v in row]
        intervals.append(tuple(map(sum, zip(*terms))))
    a, b = intervals
    low, high = b[0]-a[1], b[1]-a[0]
    sign = int(low > 0)-int(high < 0)
    return {"k": k, "lower": str(low), "upper": str(high), "denominator": str(len(x)*scale),
            "sign": sign, "approx": (high+low)/(2*len(x)*scale)}


def compare(left, right):
    x, y, den = misses(left, right)
    signs = [int(b > a)-int(b < a) for a, b in zip(x, y) if a != b]
    runs = [(k, len(list(block))) for k, block in groupby(signs)]
    floors = []
    for k in (1, 2):
        lo = min(accumulate(b**k-a**k for a, b in zip(x, y)))
        floors.append(dict(k=k, min_numerator=str(lo), denominator=str(den**k), approx=lo/den**k))
    base = difference(x, y, den, 1)
    result = {"quantile_sign_runs": runs, "minimum_partial_sums": floors, "crossing": None,
              "differences": [base]+[difference(x, y, den, k) for k in (2, 4, 16, 64)]}
    if len(runs) == 2 and base["sign"] == runs[-1][0]:
        # Single crossing proved separately. Exponentiate only with outward rounding.
        def sign(k):
            d = difference(x, y, den, k)["sign"]
            if not d:
                raise ArithmeticError("insufficient precision or exact tie")
            return d
        lo, hi = 1, 2
        while sign(hi) == base["sign"]:
            if hi >= 2**30:
                raise ArithmeticError("no bracket within search budget")
            lo, hi = hi, 2*hi
        while hi > lo+1:
            middle = (lo+hi)//2
            if sign(middle) == base["sign"]:
                lo = middle
            else:
                hi = middle
        result["crossing"] = [difference(x, y, den, k) for k in (lo, hi)]
    return result


def study(name, candidate, fixed="flat", frozen="frozen", gradient="gradient", full="full_sft"):
    arms = (candidate, fixed, frozen, gradient, full)
    data, summary = read(name, arms)
    pairings = [(candidate, full), (candidate, frozen), (fixed, full),
                (fixed, candidate), (fixed, frozen), (candidate, gradient)]
    tails = {a: {"below_1pct": int((p < .01).sum()), "above_90pct": int((p > .9).sum()),
                 "minimum": float(p.min()), "median": float(np.median(p)),
                 "exact": {str(k): float((-np.expm1(k*np.log1p(-p))).mean())
                           for k in (1, 2, 4, 8, 16, 32, 64, 128)}}
             for a, p in data.items()}
    bank = {}
    for a, b in pairings:
        row = compare(data[a].ravel(), data[b].ravel())
        row["per_seed_wins"] = {str(k): sum(difference(*misses(u, v), k)["sign"] == 1
                                            for u, v in zip(data[a], data[b], strict=True))
                                for k in (1, 2, 4, 8, 16, 32, 64)}
        bank[f"{a}-{b}"] = row
    return {"summary_sha256": summary, "study": name, "pairs": bank, "arms": tails}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("study")
    cli.add_argument("candidate")
    args = cli.parse_args()
    print(json.dumps(study(args.study, args.candidate), sort_keys=True, indent=2))
