"""Public episodes and a strictly local checker for the permutation transducer."""

from hashlib import sha256

import numpy as np

from ..policy import HORIZON, active


def transition_table():
    table = np.empty((8, 8), np.uint8)
    for opcode in range(8):
        if opcode < 3:
            table[opcode] = (np.arange(8) + opcode + 1) % 8
        else:
            keys = [sha256(f"domainus-rsi-c3/{opcode}/{x}".encode("ascii")).digest() for x in range(8)]
            if len(set(keys)) != 8:
                raise ValueError("permutation collision")
            for rank, state in enumerate(sorted(range(8), key=keys.__getitem__)):
                table[opcode, state] = rank
    return table


TABLE = transition_table()


def anchors(stream, count, *, warm=False):
    lengths = (stream.integers(3, 6, count, dtype=np.uint8) if warm
               else np.full(count, 5, np.uint8))
    ops = stream.integers(0, 3, (count, HORIZON), dtype=np.uint8)
    ops[~active(lengths)] = 0
    return ops, lengths


def challenges(stream, count, g):
    if not 1 <= g <= 5:
        raise ValueError("unknown exposure")
    ops, lengths = anchors(stream, count)
    row = np.arange(count)
    i = stream.integers(5, size=count)
    j = g + 2
    ops[row, i] = np.where(stream.integers(2, size=count), j, stream.integers(3, j+1, count))
    if g >= 2:
        extra = stream.integers(2, size=count).astype(bool)
        other = (i + stream.integers(1, 5, count)) % 5
        ops[row[extra], other[extra]] = stream.integers(3, j, extra.sum())
    return ops, lengths


def supervise(stream, ops, lengths, *, privileged=False):
    if (not privileged and ops.max() > 2) or np.any((lengths < 3) | (lengths > 5)):
        raise ValueError("label request outside public scope")
    states = np.empty_like(ops)
    x = np.zeros(len(ops), np.uint8)
    for t, op in enumerate(ops.T):
        x = TABLE[op, x]
        states[:, t] = x
    return ops, lengths, states + 8*stream.integers(2, size=ops.shape, dtype=np.uint8)


def valid_programs(ops, lengths, tokens):
    """Compare adjacent proposed states. The optimizer receives only a selected program."""
    history = np.zeros_like(tokens)
    history[..., 1:] = tokens[..., :-1] % 8
    local = TABLE[ops[:, None, :], history]
    return ((local == tokens % 8) | ~active(lengths)[:, None, :]).all(-1)
