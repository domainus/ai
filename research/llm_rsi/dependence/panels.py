"""An exchangeable adversarial panel. The filter sees only grades and independent coins."""

from fractions import Fraction as F
from math import comb, lcm

import numpy as np

from ..law import Channel, PERFECT, adaptive
from .design import INITIAL_COUNT
from .moments import NEG, POS, TICKS, distribution, thresholds

M = 195
R = F(1, 200)
BAD = distribution(M, NEG, R, (174, 24, 25))
GOOD = distribution(M, POS, R, (174, 188, 189))
CUTS = np.array(thresholds(M), dtype=np.int64)


def prefix_rate(pmf, length):
    def conditional(k):
        accepted = 0
        for j in range(4 if length == 5 else 14, length+1):
            chance = F(31, 125) if j == 25 else 1
            accepted += chance*comb(k, j)*comb(M-k, length-j)
        return F(accepted, comb(M, length))
    return sum(weight*conditional(k) for k, weight in pmf.items())


def rate(pmf):
    return sum(weight*int(CUTS[k]) for k, weight in pmf.items())/TICKS


ROBUST = Channel(0, rate(GOOD), 0, rate(BAD))
SHORT = Channel(0, prefix_rate(GOOD, 5), 0, prefix_rate(BAD, 5))
COPY = Channel(0, prefix_rate(GOOD, 25), 0, prefix_rate(BAD, 25))


def rule_name(arm):
    rule = arm.removeprefix("search_").removeprefix("frozen_")
    return {"abstain": "fallback", "anchor_sft": "rank", "full_sft": "rank"}.get(rule, rule)


def channel(arm, count=INITIAL_COUNT):
    raw = adaptive(F(int(count), 900))
    return {"fallback": ROBUST, "short5": SHORT, "copy25": COPY, "rank": raw,
            "cap": raw.capped(), "perfect": PERFECT}[rule_name(arm)]


def counts(stream, shape, pmf):
    total = lcm(*(p.denominator for p in pmf.values()))
    cutoffs = np.cumsum([int(p*total) for p in pmf.values()], dtype=np.int64)
    draws = stream.integers(total, size=shape)
    return np.array(list(pmf), np.uint8)[np.searchsorted(cutoffs, draws, side="right")]


def panel(valid, previous, stream):
    if not 0 <= previous <= 900:
        raise ValueError("invalid adaptive history")
    # Both potential counts are drawn so counterfactuals reuse the same random stream.
    j = np.where(valid, counts(stream, valid.shape, GOOD), counts(stream, valid.shape, BAD))
    middle = stream.permuted(np.arange(M) < j[..., None], axis=-1)
    cut = np.where(valid, 1050, 1350-previous).astype(np.uint16)
    top = (~middle) & (stream.integers(3150, size=middle.shape, dtype=np.uint16) < cut[..., None])
    return {"middle": np.packbits(middle, axis=-1), "top": np.packbits(top, axis=-1),
            "coin": stream.integers(TICKS, size=valid.shape, dtype=np.int64),
            "tie": stream.integers(125, size=valid.shape, dtype=np.uint8)}


def decide(rule, grades):
    """Return the actual score and earliest determining prefix for the 195-call rule."""
    votes = np.unpackbits(grades["middle"], axis=-1, count=M)
    used = None
    if rule in ("rank", "cap"):
        high = grades["top"][..., 0] >> 7
        raw = votes[..., 0]+2*high
        scores = np.minimum(raw, 1) if rule == "cap" else raw
    elif rule == "short5":
        scores = votes[..., :5].sum(-1) >= 4
    elif rule == "copy25":
        count = votes[..., :25].sum(-1)
        scores = (count >= 14) & ((count < 25) | (grades["tie"] < 31))
    elif rule == "fallback":
        coin = grades["coin"]
        target = np.searchsorted(CUTS, coin, side="right")[..., None]
        cumulative = votes.cumsum(axis=-1, dtype=np.uint8)
        yes = cumulative >= target
        no = cumulative+np.arange(M-1, -1, -1, dtype=np.uint8) < target
        used = ((yes | no).argmax(-1)+1).astype(np.uint8)
        scores = coin < CUTS[cumulative[..., -1]]
        if not np.array_equal(np.take_along_axis(yes, (used-1)[..., None], axis=-1)[..., 0], scores):
            raise ArithmeticError("prefix changed the decision")
    else:
        raise ValueError("unknown policy")
    return scores.astype(np.uint8), used


def observe(arm, valid, previous, stream):
    rule = rule_name(arm)
    if rule == "perfect":
        return valid.astype(np.uint8), {}
    grades = panel(valid, previous, stream)
    scores, used = decide(rule, grades)
    if used is not None:
        grades["first_decision"] = used
    return scores, grades
