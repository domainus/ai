"""Canonical public statistics, one line per 8-program group, no program text."""

import numpy as np

ALPHABET = np.frombuffer(b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_", np.uint8)
LOOKUP = np.full(256, 255, np.uint8)
LOOKUP[ALPHABET] = np.arange(64, dtype=np.uint8)
MODELS = ("0", "A", "B", "P")
GROUPS = 7680
WIDTH = 8
COLUMNS = WIDTH*len(MODELS)


def cell(grade, left, right):
    """Four public execution outcomes, two counts of votes above threshold."""
    for x in (grade, left, right):
        if (x.shape != (GROUPS*WIDTH,) or x.dtype.kind not in "iu"
                or (x < 0).any() or (x > 3).any()):
            raise ValueError("grade or vote count")
    return (16*grade+4*left+right).astype(np.uint8).reshape(GROUPS, WIDTH)


def check(arity, large):
    if (arity.shape != (GROUPS,) or large.shape != (GROUPS,)
            or arity.dtype.kind not in "iu" or large.dtype.kind not in "iu"
            or (arity < 4).any() or (arity > 8).any() or (large < 0).any() or (large > 1).any()
            or not np.all(np.bincount(2*(arity.astype(int)-4)+large.astype(int), minlength=10) == 768)):
        raise ValueError("unbalanced public cells")


def encode(arity, large, panels):
    check(arity, large)
    if set(panels) != set(MODELS):
        raise ValueError("probe roster")
    codes = np.concatenate([panels[i] for i in MODELS], axis=1)
    if (codes.shape != (GROUPS, COLUMNS) or codes.dtype != np.uint8 or (codes >= 64).any()
            or any(x.shape != (GROUPS, WIDTH) for x in panels.values())):
        raise ValueError("group layout")
    data = np.empty((GROUPS, COLUMNS+3), np.uint8)
    data[:, 0], data[:, 1] = arity+48, large+48
    data[:, 2:-1] = ALPHABET[codes]
    data[:, -1] = 10
    return data.tobytes()


def decode(blob):
    a = np.frombuffer(blob, np.uint8).reshape(GROUPS, COLUMNS+3)
    arity, large = a[:, 0].astype(int)-48, a[:, 1].astype(int)-48
    check(arity, large)
    code = LOOKUP[a[:, 2:-1]].reshape(GROUPS, len(MODELS), WIDTH)
    if not (a[:, -1] == 10).all() or (code >= 64).any():
        raise ValueError("unexpected count encoding")
    return arity, large, {i: (x//16, (x//4) % 4, x % 4)
                          for i, x in zip(MODELS, code.transpose(1, 0, 2), strict=True)}
