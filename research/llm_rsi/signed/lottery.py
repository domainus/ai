"""Exact categorical draws for integer signed scores with rational odds 65/64."""

from bisect import bisect_right
from itertools import accumulate

import numpy as np

WORD = 1 << 64
LIMIT = 6*184


def weights(scores):
    """Clear all denominators on a row before forming its CDF."""
    row = tuple(map(int, scores))
    if len(row) != 8 or any(v != i for v, i in zip(scores, row, strict=True)) or max(row)-min(row) > LIMIT:
        raise ValueError("invalid score row")
    lo, hi = min(row), max(row)
    return tuple(65**(s-lo) << (6*(hi-s)) for s in row)


def refine(boundaries, prefix, stream, extra):
    """Read until the whole half-open dyadic interval fits in one CDF cell."""
    base = WORD
    total = boundaries[-1]
    while True:
        k = bisect_right(boundaries, (prefix*total)//base)
        if (prefix+1)*total <= base*boundaries[k]:
            return k
        word = int(stream.bit_generator.random_raw())
        extra.append(word)
        prefix = prefix*WORD+word
        base *= WORD


def draw(counts, words, stream):
    cdf = tuple(accumulate(counts))
    cuts = np.array([c*WORD//cdf[-1] for c in cdf[:-1]], dtype=np.uint64)
    out = np.searchsorted(cuts, words)
    # An exact dyadic boundary (including a uniform row) may need no extra word.
    extra = []
    for i in np.flatnonzero(words == cuts[np.minimum(out, len(cuts)-1)]):
        more = []
        out[i] = refine(cdf, int(words[i]), stream, more)
        extra.extend((int(i), w) for w in more)
    return out, extra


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
