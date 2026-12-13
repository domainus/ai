"""Recover public, checkable incompatibilities from encountered dead jobs."""
import numpy as np


def blocks(matrix, job, workers):
    """A complete assignment cannot take these mutually compatible workers together."""
    i = np.asarray(workers)
    if (i.ndim != 1 or not len(i) or i.dtype.kind not in "ui" or i.min() < 0
            or i.max() >= len(matrix) or not 0 <= job < matrix.shape[1]):
        return False
    uses = matrix[i].sum(0)
    if uses[job] or uses.max() > 1:
        return False
    providers = matrix[matrix[:, job]]
    return bool(len(providers) and providers[:, uses.astype(bool)].any(1).all())


def core(matrix, job, prefix, reverse=False):
    """Delete dispensable decisions, preserving one blocker per provider."""
    overlap = matrix[prefix] @ matrix[matrix[:, job]].T
    needed = overlap.sum(0)
    if not len(needed) or needed.min() < 1:
        raise ValueError("unproved dead end")
    members = []
    for k in (reversed(range(len(prefix))) if reverse else range(len(prefix))):
        if (needed[overlap[k]] > 1).all():
            needed -= overlap[k]
        else:
            members.append(prefix[k])
    return tuple(sorted(members))


def unpack(matrix, log):
    """All returned clauses can be rechecked without rerunning DFS or trusting its scores."""
    trail = []
    for d, i, j in log.tolist():
        if not 0 <= d <= len(trail) or not 0 <= i < len(matrix):
            raise ValueError("malformed trace")
        trail[d:] = [i]
        if j != -1:
            if not blocks(matrix, j, trail):
                raise ValueError("false blockage")
            c = core(matrix, j, trail)
            if not blocks(matrix, j, c):
                raise ArithmeticError("invalid proof")
            yield tuple(trail), j, c
