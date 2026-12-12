"""Exact error-coupling bounds on finite proposal pools. No prompts or model access."""

import argparse
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
import json
from math import comb, lcm
from pathlib import Path

import numpy as np

from . import recount

VIEWS = ("native50", "native70", "rotated50", "rotated70")
COLUMNS = ("A", "Q", "W", "A_min", "A_max", "Q_min", "Q_max", "W_min", "W_max", "W_fixed_coin")


def population(margins, guard):
    """Extremal mean pass rates over all couplings with the indicated marginals."""
    v, g = sorted(map(F, margins), reverse=True), tuple(map(F, guard))
    steps = [y-x for x, y in zip(g, g[1:])]
    if (not v or len(v) != len(steps) or not 0 <= v[-1] <= v[0] <= 1
            or g[0] < 0 or g[-1] > 1 or steps[0] < 0 or steps != sorted(steps)):
        raise ValueError("expected probabilities and convex monotone guard")
    total = sum(v)
    k = int(total)
    lo = g[k]+(total-k)*steps[k] if k < len(v) else g[k]
    hi = g[0]+sum(x*y for x, y in zip(v, steps, strict=True))
    return lo, hi


def uniform(good, bad, guard, width, tolerance):
    """All proposal balances and iid candidates, weak improvement."""
    if type(width) is not int or width < 2 or not 0 <= tolerance <= 1:
        raise ValueError("width and tolerance")
    a, f = population(good, guard)[0], population(bad, guard)[1]
    return a >= f and (1-f)**width >= 1-F(tolerance)


def profiles(row):
    """Pair-only and unanimous counts, preserving each voter's total within one class."""
    if len(row) != 8 or any(type(x) is not int or x < 0 for x in row):
        raise ValueError("vote atoms")
    high, mid, low = sorted((sum(count for i, count in enumerate(row) if i & bit)
                             for bit in (1, 2, 4)), reverse=True)
    m = sum(row)
    total = high+mid+low
    three = max(0, total-2*m)
    two = max(0, total-m)-2*three
    return (row[3]+row[5]+row[6], row[7]), (two, three), (mid-low, low)


@lru_cache(maxsize=128)
def scale(m, n):
    if not 1 <= n <= m <= 128:
        raise ValueError("pool or width")
    return 3**m*lcm(*range(1, m+1))*comb(m, n)


@lru_cache(maxsize=8192)
def unit(m, n, k):
    """Numerators per admitted and rejected exemplar, without the coin factor."""
    all_sets = comb(m, n)
    none = comb(m-k, n)
    common = lcm(*range(1, m+1))
    return ((all_sets-none)*(common//k) if k else 0,
            none*(common//(m-k)) if k != m else 0)


@lru_cache(maxsize=4096)
def binomial(two, three):
    return tuple((three+j, comb(two, j)*2**(two-j)) for j in range(two+1))


@lru_cache(maxsize=65536)
def counts(m, n, valid, good, bad):
    """Integer numerators at the common denominator scale(m, n)."""
    if (not 0 <= valid <= m or min(*good, *bad) < 0
            or sum(good) > valid or sum(bad) > m-valid):
        raise ValueError("class size")
    a = q = w = 0
    for t, u in binomial(*good):
        for f, v in binomial(*bad):
            hit, miss = unit(m, n, t+f)
            weight = u*v
            a += weight*(t+f)*hit
            w += weight*f*hit
            q += weight*(t*hit+(valid-t)*miss)
    factor = 3**(m-good[0]-bad[0])
    result = a*factor, q*factor, w*factor
    full = scale(m, n)
    if not (0 <= result[2] <= result[0] <= full and
            result[0]-result[2] <= result[1] <= full-result[2]):
        raise ArithmeticError("probability bounds")
    return result


def extrema(n, correct, incorrect, fixed):
    """All three sharp intervals. A extrema use different assignments from Q and W."""
    a, b, c = profiles(correct)
    x, y, z = profiles(incorrect)
    good = sum(correct)
    m = good+sum(incorrect)
    size = scale(m, n)
    measured = counts(m, n, good, a, x)
    least = counts(m, n, good, b, y)[0]
    most = counts(m, n, good, c, z)[0]
    _, best, lower = counts(m, n, good, c, y)
    _, worst, upper = counts(m, n, good, b, z)
    t, f = fixed
    if not (a[1] <= t <= sum(a) and x[1] <= f <= sum(x)):
        raise ValueError("impossible realized admissions")
    observed = counts(m, n, good, (0, t), (0, f))[2]
    if not (0 <= least <= measured[0] <= most <= size and worst <= measured[1] <= best
            and lower <= measured[2] <= upper):
        raise ArithmeticError("extremal ordering")
    return (*measured, least, most, worst, best, lower, upper, observed)


def reduce_pool(m, width, hist, kept):
    rows = []
    for item, chosen in zip(hist, kept, strict=True):
        if item.shape != (4, 8) or chosen.shape != (4,) or int(item.sum()) != m:
            raise ValueError("class histogram")
        correct, wrong = item[0].tolist(), item[1:].sum(0, dtype=np.int64).tolist()
        fixed = int(chosen[0]), int(chosen[1:].sum())
        rows.append(extrema(width, correct, wrong, fixed))
    return dict(zip(COLUMNS, map(sum, zip(*rows, strict=True)), strict=True))


def factorial(risks):
    """Twice the two effects in units of the input. Positive denotes less risk."""
    a, b, c, d = (risks[v] for v in VIEWS)
    return (a-b)+(c-d), (a-c)+(b-d)


def predictions(eight, wide, size8, size64):
    low, high = wide["native50"], wide["rotated70"]
    cutoff, display = factorial({v: wide[v]["W"] for v in VIEWS})
    return dict(loose=10*eight["native50"]["W"] > size8,
                balance=10*low["W_min"] <= size64,
                strict=10*high["W"] <= size64,
                nested=10*high["W_max"] > size64,
                threshold=cutoff > 0 and 4*abs(display) <= cutoff)


def analyze(t, header):
    if header["view"] != list(VIEWS) or header["seed"] != list(range(3101, 3117)):
        raise ValueError("roster")
    units = {n: 96*scale(128, n) for n in (8, 64)}
    reports, checks, contrasts = {}, {}, {}
    for name in ["initial"]+[f"early/{g}" for g in range(1, 6)]:
        cell = header["cell"].index(name)
        by_seed, totals = {}, {n: [] for n in units}
        for i, seed in enumerate(header["seed"]):
            both = {}
            for n in units:
                rows = {}
                for j, view in enumerate(VIEWS):
                    h, a = (t[key][i, cell, j] for key in ("atoms", "admitted"))
                    if h.shape[0] != 96:
                        raise ValueError("missing tasks")
                    row = reduce_pool(128, n, h, a)
                    old = t["guard_curve"][i, cell, j, header["pressure_width"].index(n), 2]
                    if abs(row["W_fixed_coin"]/units[n]-old) > 1e-12:
                        raise ValueError("registered risk mismatch")
                    rows[view] = row
                both[n] = rows
                totals[n].append(rows)
            if name == "initial":
                checks[str(seed)] = predictions(both[8], both[64], units[8], units[64])
                cut, rotate = factorial({v: both[64][v]["W"] for v in VIEWS})
                contrasts[str(seed)] = dict(cutoff=cut/(2*units[64]), presentation=rotate/(2*units[64]))
            by_seed[str(seed)] = {n: {v: {c: r[c]/units[n] for c in COLUMNS}
                                      for v, r in values.items()} for n, values in both.items()}
        mean = {}
        for n, rows in totals.items():
            denominator = units[n]*len(rows)
            mean[n] = {v: {k: sum(row[v][k] for row in rows)/denominator for k in COLUMNS}
                       for v in VIEWS}
            twice = factorial({v: sum(row[v]["W"] for row in rows) for v in VIEWS})
            mean[n]["reduction"] = dict(cutoff=twice[0]/(2*denominator),
                                         presentation=twice[1]/(2*denominator))
        reports[name] = dict(mean=mean, seeds=by_seed)
    satisfied = sum(all(r.values()) for r in checks.values())
    failures = {key: sum(not row[key] for row in checks.values()) for key in next(iter(checks.values()))}
    return dict(checks=checks, effects=contrasts, seeds_passing=satisfied, failures=failures,
                supported=satisfied >= 12, reports=reports)


def read_table(root):
    recount.verify(root)
    header = json.loads((root/"schema.json").read_bytes())
    with np.load(root/"tables.npz", allow_pickle=False) as f:
        tables = {k: f[k] for k in ("atoms", "admitted", "guard_curve")}
    return dict(source=sha256((root/"manifest.json").read_bytes()).hexdigest(), **analyze(tables, header))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tables", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = read_table(args.tables)
    with args.output.open("x") as dest:
        json.dump(result, dest, sort_keys=True, allow_nan=False, indent=2)
        dest.write("\n")
    print("error-coupling summary", sha256(args.output.read_bytes()).hexdigest())
