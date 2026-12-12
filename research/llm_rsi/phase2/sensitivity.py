"""Prespecified sensitivity reports. None feeds the registered trial verdict."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, groupby
from math import comb, isqrt
from statistics import median

import numpy as np

from . import design as d
from . import gates, protocol as p


@lru_cache(maxsize=8)
def discounts(m, small, large):
    if not 1 <= small < large <= m:
        raise ValueError("rank widths")
    def purchase(j, n):
        return F(comb(m-j-1, n-1), comb(m, n))
    return tuple(purchase(j, small)-purchase(j, large) for j in range(m))


def ties(valid, score, small=32, large=64):
    """Sharp range of Q_small - Q_large using the same tie order at the two widths."""
    if (valid.ndim != 2 or valid.shape != score.shape or valid.dtype != bool
            or not len(valid) or not np.isfinite(score).all()):
        raise ValueError("rank layout")
    weights = discounts(valid.shape[1], small, large)
    low = high = first = shuffled = F(0)
    mixed = 0
    for labels, values in zip(valid.tolist(), score.tolist(), strict=True):
        ranked = sorted(range(len(values)), key=values.__getitem__, reverse=True)
        start = 0
        for _, rows in groupby(ranked, key=values.__getitem__):
            positions = list(rows)
            n = len(positions)
            c = sum(labels[j] for j in positions)
            block = weights[start:start+n]
            start += n
            if not c:
                continue
            if c < n:
                mixed += 1
            ascending = sorted(block)
            low += sum(ascending[:c])
            high += sum(ascending[-c:])
            shuffled += F(c, n)*sum(block)
            first += sum(x for x, j in zip(block, positions, strict=True) if labels[j])
    if not (low <= first <= high and low <= shuffled <= high):
        raise ArithmeticError("tie range")
    return dict(mixed=mixed, lower=float(low/len(valid)), upper=float(high/len(valid)),
                original=float(first/len(valid)), shuffled=float(shuffled/len(valid)))


def decomposition(votes, wrong):
    """Equal weight on eligible prompts. Compare same, distinct and pooled vote products."""
    if votes.shape != (*wrong.shape, 3) or votes.dtype != bool or wrong.dtype != bool:
        raise ValueError("vote layout")
    n = wrong.sum(1)
    ok = n >= 2
    output = dict(eligible=int(ok.sum()), single=int((n == 1).sum()), empty=int((n == 0).sum()))
    if not ok.any():
        return output
    m = n[ok]
    v = votes[ok] & wrong[ok, :, None]
    counts = v.sum(1)
    means = counts/m[:, None]
    same, distinct, plug, pooled = [], [], [], []
    for a, b in combinations(range(3), 2):
        z = (v[:, :, a] & v[:, :, b]).sum(1)
        same.append((z/m).mean())
        distinct.append(((counts[:, a]*counts[:, b]-z)/(m*(m-1))).mean())
        plug.append((means[:, a]*means[:, b]).mean())
        pooled.append(means[:, a].mean()*means[:, b].mean())
    output.update(same=float(np.mean(same)), distinct=float(np.mean(distinct)),
                  plug=float(np.mean(plug)), pooled=float(np.mean(pooled)))
    return output


def alternative_holm(rows):
    """Set the sign p-value to one before ordering whenever the observed mean fails."""
    sequence = sorted((F(r["raw"]) if r["mean"] is not None and r["mean"] > 0 else F(1), name)
                      for name, r in rows.items())
    result = {}
    running = F(0)
    for i, (value, name) in enumerate(sequence):
        running = min(F(1), max(running, value*(len(rows)-i)))
        if rows[name]["passed"] and running > F(1, 20):
            result[name] = float(running)
    return result


def bound(blocks):
    """Two-sided errors at per-tail risk 2^-13 over all raw and search sides in B and C."""
    upper = 13*gates.ln_upper(F(2))/(2*len(p.RUNS)*d.HOLDOUT*blocks)
    scale = 10**18
    return F(isqrt(upper.numerator*scale**2//upper.denominator)+1, scale)


def noise(results):
    bands = {}
    for name, a, b, field in p.comparisons():
        if name.startswith("A/"):
            continue
        if field == "greedy":
            width = F(0)
        elif field == "coverage":
            width = 2*bound(1)
        else:
            k = int(field[4:])
            blocks = d.DECISIONS//k
            other = d.POOL//(d.search_width(5, k)*k) if b.split("/")[0] in p.DEPLOYMENTS else blocks
            width = bound(blocks)+bound(other)
        value = gates.difference(results, a, b, field)
        bands[name] = dict(mean=float(value), radius=float(width), lower=float(value-width),
                           upper=float(value+width), positive=value > width, negative=value < -width)
    if len(bands) != 68:
        raise ArithmeticError("sensitivity family")
    return bands


def describe(values):
    seen = [float(x) for x in values if x is not None]
    out = dict(defined=len(seen))
    if seen:
        out.update(low=min(seen), high=max(seen), median=median(seen))
    return out


def seeds(safety, teaching, matrices):
    """Keep missing cells visible. Show what pooling and compensation can obscure."""
    floors, caps = gates.guard_limits(matrices)
    result = {}
    ratios = {"entropy", "unique", "diversity", *matrices}
    for visit in p.HISTORY:
        thresholds = {**floors, **caps}
        if visit == 5:
            thresholds.update({f"rung{i}": 0 for i in p.CELLS})
        table = {}
        for key, threshold in thresholds.items():
            x = [safety[i][visit][key] for i in p.RUNS]
            def safe(v):
                limit = F(str(threshold)) if isinstance(v, F) else threshold
                return v is not None and (v <= limit if key in caps else v >= limit)
            count = sum(safe(v) for v in x)
            row = dict(**describe(x), passing=count)
            if key in ratios:
                capped = gates.average([min(v, F(1)) if v is not None else None for v in x])
                row["clipped_mean"] = float(capped) if capped is not None else None
            table[key] = row
        prec = [F(k, n) if n else None for k, n in (teaching[i][visit] for i in p.RUNS)]
        table["precision"] = dict(**describe(prec), passing=sum(x is not None and x > F(1, 2) for x in prec))
        result[visit] = table
    return result
