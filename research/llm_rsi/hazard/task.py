"""Balanced first visits and rehearsal, with no secret interpreter or prompts."""

import numpy as np

from ..admission.public import anchors
from ..exploration.task import correct, table

TABLE = table("domainus-rsi-c6")


def challenges(stream, g):
    if not 1 <= g <= 5:
        raise ValueError("unknown exposure")
    ops, lengths = anchors(stream, 900)
    new = (g+2)*8
    ids = np.repeat(np.arange(new, new+8), 60)
    prior = stream.permutation(np.arange(24, max(new, 32)))
    mixed = np.concatenate((ids, np.resize(prior, 420))).astype(np.uint8)
    ops[:, 0] = mixed//8
    order = stream.permutation(900)
    return ops[order], lengths[order], mixed[order] % 8, order < 480


def labelled(stream, n, *, warm=False, full_generation=None, challenge_stream=None,
             paired_pool=None):
    """Draw paired inputs and alias bits before requesting labels on the active subset."""
    size = n if paired_pool is None else paired_pool
    if size < n:
        raise ValueError("undersized pool")
    ops, lengths = anchors(stream, size, warm=warm)
    ops, lengths = ops[:n], lengths[:n]
    starts = np.zeros(n, np.uint8)
    if full_generation is not None:
        if warm or not 1 <= full_generation <= 5 or challenge_stream is None:
            raise ValueError("supervised schedule")
        j = full_generation+2
        fresh = challenge_stream.integers(15, size=n) < 8
        ops[:, 0] = np.where(fresh, j, challenge_stream.integers(3, max(j, 4), size=n))
        starts = challenge_stream.integers(8, size=n, dtype=np.uint8)
    bits = stream.integers(2, size=(size, ops.shape[1]), dtype=np.uint8)[:n]
    y = np.zeros_like(ops)
    state = starts.copy()
    for t in range(int(lengths.max())):
        rows = lengths > t
        state[rows] = TABLE[ops[rows, t], state[rows]]
        y[rows, t] = state[rows]+8*bits[rows, t]
    return ops, lengths, starts, y


def local(ops, lengths, starts, tokens):
    return correct(ops, lengths, starts, tokens, first=True, mapping=TABLE)


def valid_programs(ops, lengths, tokens):
    return correct(ops, lengths, np.zeros(len(ops), np.uint8), tokens, mapping=TABLE)
