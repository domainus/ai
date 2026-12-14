"""Each token must complete every unit of its displacement."""
from itertools import chain
import numpy as np


def groups(table, width, axis=False):
    t = table.task
    x, y = np.divmod(t.facts[:, 1], width)
    tx, ty = np.divmod(t.facts[:, 0], width)
    a, b, c, d = table.ops.T
    start = np.concatenate((a, b))
    if axis:
        end = np.concatenate((c, d))
        # Separate row and column boundaries. Each is crossed at most once.
        step = np.where(x[start] != x[end], np.minimum(x[start], x[end]),
                        t.cells + np.minimum(y[start], y[end]))
    else:
        step = (abs(x-tx) + abs(y-ty))[start]
    ids = t.facts[start, 0] * (2*t.cells) + step
    order = ids.argsort(kind="stable")
    sizes = np.flatnonzero(np.diff(ids[order])) + 1
    values = (order % len(a)).tolist()
    return [values[i:j] for i,j in zip(chain([0], sizes), chain(sizes, [len(order)]))]


def clauses(table, width, mode):
    if mode == "rank":
        return groups(table, width)
    if mode == "axis":
        return groups(table, width, True)
    if mode == "both":
        return list(dict.fromkeys(tuple(g) for a in (False, True) for g in groups(table, width, a)))
    raise ValueError(mode)
