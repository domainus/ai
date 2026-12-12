"""Only the opcode permutation changes. Prompt and anchor sampling are inherited."""

from hashlib import sha256

import numpy as np

from ..admission.public import anchors, challenges
from ..policy import active


def table():
    permutations = []
    for j in range(8):
        if j < 3:
            permutations.append([(x+j+1) % 8 for x in range(8)])
        else:
            keys = [sha256(f"domainus-rsi-c4/{j}/{x}".encode("ascii")).digest() for x in range(8)]
            if len(set(keys)) < 8:
                raise ValueError("duplicate opcode digest")
            permutations.append(np.argsort(sorted(range(8), key=keys.__getitem__)).tolist())
    return np.array(permutations, np.uint8)


TABLE = table()


def labelled(stream, n, *, warm=False, full_generation=None):
    if full_generation is not None:
        ops, lengths = challenges(stream, n, full_generation)
    else:
        ops, lengths = anchors(stream, n, warm=warm)
    current = np.zeros(n, np.uint8)
    target = np.empty_like(ops)
    for t, op in enumerate(ops.T):
        current = TABLE[op, current]
        target[:, t] = current
    return ops, lengths, target + 8*stream.integers(2, size=ops.shape, dtype=np.uint8)


def valid_programs(ops, lengths, tokens):
    prev = np.zeros_like(tokens)
    prev[..., 1:] = tokens[..., :-1] % 8
    legal = TABLE[ops[:, None, :], prev] == tokens % 8
    return (legal | ~active(lengths)[:, None, :]).all(-1)
