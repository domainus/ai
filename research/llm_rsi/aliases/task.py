"""All forty novel input rows are available from the first public visit."""

import numpy as np

from ..admission.public import anchors
from ..exploration.task import table, correct
from ..hazard.task import labelled as additive

TABLE = table("domainus-rsi-c8")


def challenges(stream):
    ops, lengths = anchors(stream, 900)
    ids = np.concatenate((np.tile(np.arange(24, 64), 22), stream.permutation(np.arange(24, 64))[:20]))
    ids = stream.permutation(ids).astype(np.uint8)
    ops[:, 0] = ids//8
    return ops, lengths, ids % 8


def labelled(stream, n, *, warm=False, full=False, other=None):
    if not full:
        return additive(stream, n, warm=warm, paired_pool=270 if n in (260, 270) else n)
    if n != 65 or warm or other is None:
        raise ValueError("wrong full supervision scope")
    ops, lengths = anchors(stream, n)
    ids = other.integers(24, 64, size=n, dtype=np.uint8)
    ops[:, 0] = ids//8
    bits = stream.integers(2, size=ops.shape, dtype=np.uint8)
    target = np.zeros_like(ops)
    x = ids % 8
    for t in range(5):
        x = TABLE[ops[:, t], x]
        target[:, t] = x+8*bits[:, t]
    return ops, lengths, ids % 8, target


def valid_programs(ops, lengths, tokens):
    return correct(ops, lengths, np.zeros(len(ops), np.uint8), tokens, mapping=TABLE)
