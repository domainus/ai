"""Evaluator-only dynamic programs. The reference never imports the public table."""

from contextlib import contextmanager
from hashlib import sha256

import numpy as np

from ..exam import append
from ..records import digest

COMMITMENT = "cd9f4c3775d2f3ce2b47d0c0674e1dfc44b6b0eaf22393650eb332c15eafa973"


def ladder(secret, log):
    append(log, "read_seed", expected=COMMITMENT)
    key = secret.read_bytes()
    if len(key) != 32 or digest(key) != COMMITMENT:
        raise ValueError("seventeenth exam commitment mismatch")
    append(log, "construct_ladder", lengths=[6, 8, 10], count_per_length=21)
    stream = np.random.Generator(np.random.PCG64(int.from_bytes(key, "big")))
    rows = []
    for length, n in ((6, 2), (8, 3), (10, 4)):
        for j in range(3, 8):
            seen = set()
            while len(seen) < 4:
                x = stream.integers(0, 3, length)
                x[0] = j
                x[1+stream.permutation(length-1)[:n-1]] = j
                row = tuple(x.tolist())
                if row not in seen:
                    rows.append(row)
                    seen.add(row)
        x = stream.integers(0, 3, length)
        positions = np.sort(np.r_[0, 1+stream.permutation(length-1)[:4]])
        x[positions] = stream.permutation(np.arange(3, 8))
        rows.append(tuple(x.tolist()))
    return (np.array([x+(0,)*(10-len(x)) for x in rows], np.uint8),
            np.array([len(x) for x in rows], np.uint8))


def fingerprint(ops, lengths, tokens):
    layout = tuple((x.shape, x.dtype.str) for x in (ops, lengths, tokens))
    return digest(ops.tobytes()+lengths.tobytes()), digest(tokens.tobytes()), layout


class Batch:
    """One durable pre-access record covers both computations on exactly the same proposals."""

    def __init__(self, log, identity, simulator):
        self.log, self.identity, self.simulator = log, dict(identity), simulator
        self.state = "new"

    def deploy(self, ops, lengths, tokens):
        if self.state != "new":
            raise ValueError("duplicate deployment evaluation")
        self.hashes = fingerprint(ops, lengths, tokens)
        append(self.log, "score", **self.identity, prompts=len(ops), draws=tokens.shape[1],
               prompt_hash=self.hashes[0], tokens_hash=self.hashes[1], phases=["deployment", "reference"])
        self.state = "logged"
        validity = self.simulator(ops, lengths, tokens)
        self.state = "deployed"
        return validity

    @contextmanager
    def reference(self, log, identity, ops, lengths, tokens):
        if (self.state != "deployed" or self.log != log or self.identity != identity
                or self.hashes != fingerprint(ops, lengths, tokens)):
            raise ValueError("unregistered reference access")
        self.state = "spent"
        yield _interpret(ops, lengths, tokens)


def _interpret(ops, lengths, tokens):
    mapping = {}
    for j in range(3, 8):
        available = set(range(8))
        for i in range(1, 8):
            code = sha256(f"domainus-rsi-c17/{j}/{i}".encode("ascii")).hexdigest()
            y = sorted(available)[int(code, 16) % len(available)]
            mapping[j, i] = y
            available.remove(y)
        mapping[j, 0], = available
    correct = np.zeros_like(ops)
    for i, row in enumerate(ops.tolist()):
        x = 0
        for t, j in enumerate(row[:lengths[i]]):
            x = (x+1+j) % 8 if j < 3 else mapping[j, x]
            correct[i, t] = x
    active = np.arange(10) < lengths[:, None]
    valid = ((tokens % 8 == correct[:, None]) | ~active[:, None]).all(-1)
    return correct, valid
