"""Exact static comparators on a known table of successful programs."""
from functools import lru_cache
from itertools import combinations

import numpy as np


def bits(x):
    return [int.from_bytes(np.packbits(r)) for r in x]


def greedy(matrix, budget):
    rows, hit, ids = bits(matrix), 0, []
    for _ in range(budget):
        j = max(range(len(rows)), key=lambda i: (rows[i] & ~hit).bit_count())
        ids.append(j)
        hit |= rows[j]
    return hit.bit_count(), ids


def best_four(matrix):
    return max(((a | b | c | d).bit_count(), (i, j, k, l))
               for (i, a), (j, b), (k, c), (l, d) in combinations(enumerate(bits(matrix)), 4))


def exact(matrix, budget):
    """Minimum branch action. A failed returned witness means the entire subtree is infeasible."""
    if matrix.dtype != bool or matrix.ndim != 2 or type(budget) is not int or budget < 0:
        raise ValueError("expected a Boolean coverage table and nonnegative slot budget")
    m, n = matrix.shape
    masks = bits(matrix)
    # packbits pads the last byte with low zeros.
    all_jobs = ((1 << n)-1) << (-n % 8)
    order = np.argsort(matrix.sum(0), kind="stable")
    supports = [(1 << (n-1-int(j)+(-n % 8)), np.flatnonzero(matrix[:, j]).tolist()) for j in order]

    @lru_cache(None)
    def solve(job, left):
        if not job:
            return ()
        if not left or not m:
            return None
        if left*max((p & job).bit_count() for p in masks) < job.bit_count():
            return None
        choices = next(ids for mask, ids in supports if job & mask)
        done = []
        for i in sorted(choices, key=lambda i: -(masks[i] & job).bit_count()):
            remain = job & ~masks[i]
            if any(not (small & ~remain) for small in done):
                continue
            done.append(remain)
            found = solve(remain, left-1)
            if found is not None:
                return (i, *found)
        return None
    out = solve(all_jobs, budget)
    return out, solve.cache_info().misses
