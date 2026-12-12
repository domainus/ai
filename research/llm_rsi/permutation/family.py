"""Public grader only. All ungraded rows remain invalid indexing targets."""

from hashlib import sha256

import numpy as np


def public():
    rules = np.full((8, 8), 255, np.uint8)
    for j in range(3):
        rules[j] = (np.arange(8)+j+1) % 8
    for j in range(3, 8):
        pool = list(range(8))
        for i in range(1, 8):
            code = sha256(b"domainus-rsi-c17/%d/%d" % (j, i)).digest()
            rules[j, i] = pool.pop(int.from_bytes(code, "big") % len(pool))
    rules.flags.writeable = False
    return rules


TABLE = public()


def labels(ops, starts):
    if ((ops < 3) | (ops >= 8) | (starts <= 0) | (starts >= 8)).any():
        raise ValueError("outside visible rows")
    return TABLE[ops, starts]
