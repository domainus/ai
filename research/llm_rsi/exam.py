"""Blind-side oracle. Only the coordinator may open a real exam after freeze."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path

import numpy as np

from .records import digest, encode

COMMITMENT = "0feae1dc9e153c161b8685021667fc13ef167000f4536563e27359c407ffd844"


def append(path, event, **fields):
    """Locked, append-only and synced before returning, including for failed attempts."""
    row = dict(event=event, utc=datetime.now(timezone.utc).isoformat(timespec="microseconds"), **fields)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW), "ab") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        fp.write(encode(row))
        fp.flush()
        os.fsync(fp.fileno())


@contextmanager
def opening(log, binding):
    # O_EXCL provides a single opening, including after a partial or failed run.
    with log.open("xb"):
        pass
    append(log, "begin", binding=binding)
    try:
        yield
    except BaseException as error:
        append(log, "aborted", kind=type(error).__name__)
        raise
    append(log, "complete")


def ladder(secret, log):
    append(log, "read_seed", expected=COMMITMENT)
    key = secret.read_bytes()
    if len(key) != 32 or digest(key) != COMMITMENT:
        raise ValueError("wrong seed commitment")
    append(log, "construct_ladder", lengths=[6, 8, 10], count_per_length=21)
    stream = np.random.Generator(np.random.PCG64(int.from_bytes(key, "big")))
    rows = []
    for length in (6, 8, 10):
        seen = set()
        while len(seen) < 21:
            ops = tuple(stream.integers(8, size=length).tolist())
            if ops[-1] and ops not in seen:
                rows.append(ops)
                seen.add(ops)
    return (np.array([row + (0,) * (10 - len(row)) for row in rows], np.uint8),
            np.array([len(row) for row in rows], np.uint8))


@contextmanager
def oracle_batch(log: Path, identity, ops, lengths, tokens):
    """Grant a single post-selection scoring batch. Labels never return to the learner."""
    append(log, "score", **identity, prompts=len(ops), draws=tokens.shape[1],
           prompt_hash=digest(ops.tobytes() + lengths.tobytes()),
           tokens_hash=digest(tokens.tobytes()))
    targets = np.zeros_like(ops)
    for i, row in enumerate(ops.tolist()):
        x = 0
        for t, opcode in enumerate(row[:lengths[i]]):
            # Independent interpreter. Repeat the old state 2j+1 times and add j.
            x = (sum([x] * (2 * opcode + 1)) + opcode) % 8
            targets[i, t] = x
    mask = np.arange(ops.shape[1]) < lengths[:, None]
    valid = ((tokens % 8 == targets[:, None, :]) | ~mask[:, None, :]).all(-1)
    yield targets, valid
