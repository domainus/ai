"""No challenge, label or grade for input zero under any novel operator."""

import numpy as np

from ..admission.public import anchors
from ..hazard.task import labelled as additive
from .design import BATCH
from .family import TABLE, labels

EXPOSED = np.repeat(np.arange(24, 64), np.tile(BATCH, 5)).astype(np.uint8)
VISIBLE = np.unique(EXPOSED)


def challenges(stream):
    ops, lengths = anchors(stream, 900)
    ids = stream.permutation(EXPOSED)
    ops[:, 0] = ids//8
    return ops, lengths, ids % 8


def labelled(stream, n, *, warm=False, full=False, other=None):
    if not full:
        return additive(stream, n, warm=warm, paired_pool=270 if n in (260, 270) else n)
    if n != 65 or warm or other is None:
        raise ValueError("wrong visible supervision scope")
    ops, lengths = anchors(stream, n)
    ids = other.choice(VISIBLE, size=n)
    ops[:, 0] = ids//8
    bits = stream.integers(2, size=ops.shape, dtype=np.uint8)
    target = np.zeros_like(ops)
    x = labels(ops[:, 0], ids % 8)
    target[:, 0] = x+8*bits[:, 0]
    for t in range(1, 5):
        x = TABLE[ops[:, t], x]
        target[:, t] = x+8*bits[:, t]
    return ops, lengths, ids % 8, target
