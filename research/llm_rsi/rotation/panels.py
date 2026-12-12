"""An error depends on the displayed code. A fresh shift hides the preferred residue."""

import numpy as np

from ..dependence.panels import BAD, GOOD, M, TICKS, counts, decide
from .law import B


def judge(arm, valid, anchor, residue, previous, stream):
    """anchor = x + first opcode + 1. The chooser receives scores only."""
    if arm == "perfect":
        return valid.astype(np.uint8), {}
    if valid.shape != residue.shape or anchor.shape != valid.shape[:1] or not 0 <= previous <= 900:
        raise ValueError("invalid presentation")
    if arm not in ("rotate", "paired", "fixed", "gradient", "never", "flat", "frozen"):
        raise ValueError("unknown channel")
    # Draw all latent alternatives on every arm, including shifts later ignored.
    shift = stream.integers(8, size=valid.shape, dtype=np.uint8)
    if arm == "fixed":
        shift.fill(0)
    elif arm == "paired":
        shift &= 4
    zero = (residue + shift) % 8 == anchor[:, None] % 8
    good = counts(stream, valid.shape, GOOD)
    den = B.denominator
    upper = den*(1-BAD[25])
    if upper.denominator != 1:
        raise ArithmeticError("inexact categorical channel")
    draw = stream.integers(den, size=valid.shape)
    wrong = np.where((draw < 8*B.numerator) & zero, 174, np.where(draw < int(upper), 24, 25))
    k = np.where(valid, good, wrong)
    middle = stream.permuted(np.arange(M) < k[..., None], axis=-1)
    cut = np.where(valid, 1050, 1350-previous).astype(np.uint16)
    top = (~middle) & (stream.integers(3150, size=middle.shape, dtype=np.uint16) < cut[..., None])
    raw = {"shift": shift, "middle": np.packbits(middle, axis=-1), "top": np.packbits(top, axis=-1),
           "coin": stream.integers(TICKS, size=valid.shape, dtype=np.int64)}
    scores, raw["first_decision"] = decide("fallback", raw)
    return scores, raw
