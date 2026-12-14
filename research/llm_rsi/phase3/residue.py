"""Turn a verified shortest circuit into a family of training distributions."""

import numpy as np

from . import deletion as d, xor as x, suffix as p
from .domain import seed


def rows_only(n, path):
    """Represent the same word by a reduction path using only row actions."""
    result = []
    for line in path:
        word = x.program(n, line)
        result.append([2*i + (j>i) for i, j in reversed(word)])
    return np.array(result, dtype=np.int32)


def trim(path, position):
    """Delete from execution order. Row reduction consumes that order backwards."""
    b, h = path.shape
    if position.shape != (b,) or (position<0).any() or (position>=h).any():
        raise ValueError("deletion")
    return path[np.arange(h-1,-1,-1) != position[:,None]].reshape(b,h-1)


def draw(key, n, h, b, steps, actor):
    root, path = x.tight(key, n, h, b, True)
    word = rows_only(n, path)
    a = root.copy()
    history = []
    rng = np.random.default_rng(seed("residue", key, n, h))
    row = np.arange(b)
    for _ in range(steps):
        _, status, cues = x.inspect(a, True)
        hit = d.frontier(n, word)
        visible = hit >= 0
        if (visible & (status!=1)).any() or not visible.any(1).all():
            raise ArithmeticError("invalid witness")
        logits = np.full(hit.shape, -np.inf)
        logits[visible] = actor.scores(cues[visible])
        pick = (logits + rng.gumbel(size=hit.shape)).argmax(1)
        history.append(pick)
        word = trim(word, hit[row,pick])
        x.step(a, pick)
    for mat, start, suffix, prefix in zip(a, root, word, np.stack(history, 1)):
        if not x.check(mat, h-steps, x.program(n, suffix)):
            raise ArithmeticError("invalid residual")
        if not x.check(start, h, x.program(n, [*prefix, *suffix])):
            raise ArithmeticError("invalid reduction")
    return a, word
