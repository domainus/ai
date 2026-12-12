"""One-shot access reservations. A process interruption leaves its reservation in place."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os

import numpy as np

GENESIS = "0"*64


def encode(record):
    return (json.dumps(record, separators=(",", ":"), allow_nan=False, sort_keys=True)+"\n").encode()


def fingerprint(*arrays):
    h = sha256()
    for a in arrays:
        if a.dtype.kind not in "ibuf":
            raise ValueError("unexpected array type")
        h.update(encode([a.dtype.str, list(a.shape), a.nbytes]))
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def parse(raw, binding):
    records, head, seen = [], GENESIS, set()
    for i, line in enumerate(raw.splitlines(keepends=True)):
        entry = json.loads(line)
        key = entry.get("operation")
        if (encode(entry) != line or entry.get("binding") != binding
                or entry.get("previous") != head or entry.get("seq") != i or not key
                or (i % 2 == 0 and (entry.get("event") != "reserve" or key in seen))
                or (i % 2 and (entry.get("event") != "complete" or key != records[-1]["operation"]))):
            raise ValueError(f"broken receipt {i}")
        records.append(entry)
        seen.add(key)
        head = sha256(line).hexdigest()
    return records, head


class Journal:
    """No retries of the same schedule, including races and incomplete calls."""

    def __init__(self, fd, binding, prior, head, schedule):
        self.fd, self.binding, self.head = fd, binding, head
        self.prior = prior
        self.schedule = tuple(schedule)
        self.count = len(prior)

    def _append(self, name, event, details):
        record = dict(seq=self.count, previous=self.head, utc=datetime.now(timezone.utc).isoformat(),
                      binding=self.binding, operation=name, event=event, details=details)
        line = encode(record)
        if os.write(self.fd, line) != len(line):
            raise OSError("short reservation")
        os.fsync(self.fd)
        self.count += 1
        self.head = sha256(line).hexdigest()

    def call(self, name, details, operation):
        i, pending = divmod(self.count, 2)
        if pending or i >= len(self.schedule) or name != self.schedule[i]:
            raise ValueError(f"unexpected exam operation {name}")
        self._append(name, "reserve", details)
        receipt = operation()
        self._append(name, "complete", receipt)
        return receipt


@contextmanager
def enter(path, binding, schedule, start, stop):
    """The first stage requires a fresh file. Further stages require an exact prior prefix."""
    flags = os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW
    if start == 0:
        flags |= os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if start == 0:
            parent = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        with os.fdopen(os.dup(fd), "rb") as f:
            prior, head = parse(f.read(), binding)
        if (not 0 <= start < stop <= len(schedule) or len(schedule) != len(set(schedule))
                or len(prior) != 2*start
                or [r["operation"] for r in prior[::2]] != list(schedule[:start])):
            raise ValueError("spent or out-of-order stage")
        book = Journal(fd, binding, prior, head, schedule[:stop])
        yield book
        if book.count != stop*2:
            raise ValueError("incomplete stage")
    finally:
        os.close(fd)
