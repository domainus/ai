"""Public curriculum with externally supplied initial states and additive suffixes."""

from hashlib import sha256

import numpy as np
import torch

from ..admission.public import anchors
from ..policy import active, inputs


def table(namespace):
    values = np.empty((8, 8), np.uint8)
    for j in range(3):
        values[j] = (np.arange(8)+j+1) % 8
    for j in range(3, 8):
        codes = [sha256(f"{namespace}/{j}/{s}".encode("ascii")).digest() for s in range(8)]
        if len(set(codes)) != 8:
            raise ValueError("duplicate digests")
        for rank, state in enumerate(sorted(range(8), key=codes.__getitem__)):
            values[j, state] = rank
    return values


TABLE = table("domainus-rsi-c5")


def challenges(stream, g):
    if not 1 <= g <= 5:
        raise ValueError("unknown exposure")
    ops, lengths = anchors(stream, 900)
    designated = np.arange(900) < 480
    starts = np.concatenate((np.repeat(np.arange(8, dtype=np.uint8), 60),
                             stream.integers(8, size=420, dtype=np.uint8)))
    ops[:480, 0] = g+2
    ops[480:, 0] = stream.integers(3, max(4, g+2), 420, dtype=np.uint8)
    order = stream.permutation(900)
    return ops[order], lengths[order], starts[order], designated[order]


def labelled(stream, n, *, warm=False, full_generation=None, mapping=TABLE, challenge_stream=None):
    ops, lengths = anchors(stream, n, warm=warm)
    starts = np.zeros(n, np.uint8)
    if full_generation is not None:
        if warm or not 1 <= full_generation <= 5:
            raise ValueError("invalid supervised schedule")
        j = full_generation+2
        extra = stream if challenge_stream is None else challenge_stream
        fresh = extra.integers(15, size=n) < 8
        ops[:, 0] = np.where(fresh, j, extra.integers(3, max(j, 4), size=n))
        starts = extra.integers(8, size=n, dtype=np.uint8)
    x = starts
    target = np.empty_like(ops)
    for t, op in enumerate(ops.T):
        x = mapping[op, x]
        target[:, t] = x
    target += 8*stream.integers(2, size=ops.shape, dtype=np.uint8)
    return ops, lengths, starts, target


def teacher_input(ops, starts, target):
    x = inputs(ops, target)
    x[:, 0] += torch.from_numpy(starts)
    return x


def correct(ops, lengths, starts, tokens, *, first=False, mapping=TABLE):
    if first:
        return mapping[ops[:, 0], starts][:, None] == tokens[..., 0] % 8
    prev = np.empty_like(tokens)
    prev[..., 0] = starts[:, None]
    prev[..., 1:] = tokens[..., :-1] % 8
    legal = mapping[ops[:, None, :], prev] == tokens % 8
    return (legal | ~active(lengths)[:, None, :]).all(-1)


def valid_programs(ops, lengths, tokens):
    return correct(ops, lengths, np.zeros(len(ops), np.uint8), tokens)
