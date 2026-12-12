"""The selector receives grades and a tie coin, never class labels or latent copy flags."""

from fractions import Fraction

import numpy as np

from ..law import PERFECT, adaptive
from .design import INITIAL_COUNT
from .law import SHARED, TIE, make_channel

SHORT = make_channel(5, 4, SHARED)
INDEPENDENT = make_channel(5, 4)
ROBUST = make_channel(25, 14, SHARED, TIE)


def rule_name(arm):
    return arm.removeprefix("frozen_").removeprefix("search_")


def channel(arm, count=INITIAL_COUNT):
    raw = adaptive(Fraction(int(count), 900))
    return {"rank": raw, "cap": raw.capped(), "iid5": INDEPENDENT, "shared5": SHORT,
            "robust25": ROBUST, "perfect": PERFECT, "anchor_sft": raw, "full_sft": raw}[rule_name(arm)]


def draw(stream, shape):
    return {"draws": stream.integers(7200, size=(*shape, 25), dtype=np.uint16),
            "copy": stream.integers(1000, size=shape, dtype=np.uint16),
            "coin": stream.integers(125, size=shape, dtype=np.uint8)}


def raw_grades(valid, count, draws):
    """All grade thresholds are exact multiples of 1/7200, even after verifier updates."""
    if not 0 <= count <= 900:
        raise ValueError("impossible verifier history")
    d = 2700-2*int(count)
    high = np.where(valid, 225, d).astype(np.uint16)
    passing = np.where(valid, 6750, d+900).astype(np.uint16)
    return (draws < high[..., None]).astype(np.uint8) + (draws < passing[..., None])


def replicate(grades, flag, per_mille=50):
    return np.where((flag < per_mille)[..., None], grades[..., :1], grades)


def admit(rule, grades, coin):
    """All rules return grades. First maximum handles both ties and all-zero fallback."""
    if rule == "rank":
        return grades[..., 0]
    if rule == "cap":
        return (grades[..., 0] > 0).astype(np.uint8)
    if rule in ("iid5", "shared5"):
        return ((grades[..., :5] == 1).sum(-1) >= 4).astype(np.uint8)
    if rule == "robust25":
        middle = (grades == 1).sum(-1)
        return ((middle >= 14) & ((middle != 25) | (coin < 31))).astype(np.uint8)
    raise ValueError("unknown noisy filter")


def observe(arm, valid, count, noise):
    rule = rule_name(arm)
    if rule == "perfect":
        return valid.astype(np.uint8)
    if rule in ("anchor_sft", "full_sft"):
        rule = "rank"
    panel = raw_grades(valid, count, noise["draws"])
    if rule != "iid5":
        panel = replicate(panel, noise["copy"])
    return admit(rule, panel, noise["coin"])
