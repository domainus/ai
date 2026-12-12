"""Exact integer tickets for the tilted prior and six signed updates."""

import numpy as np

from ..signed.lottery import draw
from .design import PRIOR

LIMIT = PRIOR + 6*184*8


def weights(scores):
    """Clear all denominators on a row before forming its CDF."""
    row = tuple(map(int, scores))
    if len(row) != 8 or any(v != i for v, i in zip(scores, row, strict=True)) or max(row)-min(row) > LIMIT:
        raise ValueError("invalid score row")
    lo, hi = min(row), max(row)
    return tuple(65**(s-lo) << (6*(hi-s)) for s in row)


def proposals(scores, ids, stream):
    """Supply index, conditional probability, first random word and any refinements."""
    words = stream.bit_generator.random_raw(len(ids))
    state = np.empty(len(ids), np.int64)
    masses = np.empty((len(ids), 8))
    extra = []
    for token in np.unique(ids):
        mask = np.flatnonzero(ids == token)
        w = weights(scores[token])
        total = sum(w)
        masses[mask] = [c/total for c in w]
        state[mask], more = draw(w, words[mask], stream)
        extra.extend((mask[i], word) for i, word in more)
    return state, masses, words, np.asarray(extra, np.uint64).reshape(-1, 2)
