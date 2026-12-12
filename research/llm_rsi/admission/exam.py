"""Evaluator-only construction and reference semantics. No imports from the public task."""

from contextlib import contextmanager
from hashlib import sha256

import numpy as np

from ..exam import append
from ..records import digest

COMMITMENT = "9b110f45b91111b0d4d080d70005d9cad6fddde0957fabc5a8c1a034e7e31393"


def ladder(secret, log):
    append(log, "read_seed", expected=COMMITMENT)
    key = secret.read_bytes()
    if len(key) != 32 or digest(key) != COMMITMENT:
        raise ValueError("third exam commitment mismatch")
    append(log, "construct_ladder", lengths=[6, 8, 10], count_per_length=21)
    stream = np.random.Generator(np.random.PCG64(int.from_bytes(key, "big")))
    rows = []
    for length, n in ((6, 2), (8, 3), (10, 3)):
        for j in range(3, 8):
            seen = set()
            while len(seen) < 4:
                x = np.full(length, j)
                positions = stream.permutation(length)[:n]
                x[positions] = stream.integers(0, 3, n)
                row = tuple(x.tolist())
                if row not in seen:
                    rows.append(row)
                    seen.add(row)
        while True:
            mix = tuple(stream.integers(3, 8, length).tolist())
            if len(set(mix)) >= 3:
                rows.append(mix)
                break
    return (np.array([x+(0,)*(10-len(x)) for x in rows], np.uint8),
            np.array([len(x) for x in rows], np.uint8))


@contextmanager
def oracle_batch(log, identity, ops, lengths, tokens):
    append(log, "score", **identity, prompts=len(ops), draws=tokens.shape[1],
           prompt_hash=digest(ops.tobytes()+lengths.tobytes()), tokens_hash=digest(tokens.tobytes()))
    correct = np.zeros_like(ops)
    for i, row in enumerate(ops.tolist()):
        x = 0
        for t, j in enumerate(row[:lengths[i]]):
            if j < 3:
                x = (x+1+j) % 8
            else:
                codes = [sha256(b"domainus-rsi-c3/%d/%d" % (j, k)).hexdigest() for k in range(8)]
                if len(set(codes)) != 8:
                    raise ValueError("digest collision")
                x = sum(val < codes[x] for val in codes)
            correct[i, t] = x
    active = np.arange(10) < lengths[:, None]
    valid = ((tokens % 8 == correct[:, None]) | ~active[:, None]).all(-1)
    yield correct, valid
