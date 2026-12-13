"""Count exact terminal cells without visiting all 12! profiles."""
from collections import Counter
from functools import lru_cache
from math import factorial

import numpy as np

from . import inquiry_rule as q


def pack(h):
    """Delete determined rows and ranks. Retain relative order of every remaining row."""
    support = h > 0
    keep = support.sum(1) > 1
    if not keep.any():
        return ()
    cols = support[keep].any(axis=0)
    assert int(keep.sum()) == int(cols.sum())
    return tuple(map(int, support[keep][:, cols] @ (1 << np.arange(cols.sum()))))


def isolate(h, preferred):
    """Maximize singleton replies. Keep the preferred test when it is already optimal."""
    size = int(h[0].sum())
    if size <= 2:
        return preferred
    left = np.cumsum(h, axis=1)
    option = (left == 1) | (left == size-1)
    i, t = preferred
    if option[i, t-1] or not option.any():
        return preferred
    row, col = np.argwhere(option)[0]
    return int(row), int(col)+1


def capacity(size, levels):
    """Maximum singletons if any binary question is permitted."""
    limit = 1 << levels
    return size if size <= limit else limit-1


def split(h, levels, cap=True):
    """Prefer preserving singleton capacity, then balance. Tie by posterior rank mask."""
    total = int(h[0].sum())
    rows = (h > 0) @ (1 << np.arange(len(h)))
    choices = []
    for i, mask in enumerate(rows):
        left = 0
        for t, value in enumerate(h[i], 1):
            if not value:
                continue
            left += int(value)
            if left == total:
                break
            right = total-left
            score = capacity(left, levels-1)+capacity(right, levels-1) if cap else 0
            choices.append((-score, abs(right-left), int(mask), i, t))
    return min(choices)[-2:] if choices else None


def plan(kernel, n, steps, ask):
    masks = ((1 << n)-1,)*n
    trace = []
    for k in range(steps, 0, -1):
        i, t = split(kernel.counts(masks), k) or (0, n)
        yes = ask(i, t)
        masks = q.update(masks, i, t, yes)
        trace.append((i, t, yes))
    return trace


def census(kernel, n, steps, policy):
    if policy not in (q.BASE, "capacity", "sorted"):
        raise ValueError("unsupported tie order")

    @lru_cache(None)
    def sub(masks, k):
        if not masks:
            return Counter({1: 1}), 0, 0
        h = kernel.counts(masks)
        size = int(h[0].sum())
        if not k:
            return Counter({size: 1}), 0, 0
        if policy == q.BASE:
            slots = np.zeros((len(masks), n), dtype=np.int64)
            slots[:, :len(masks)] = h
            i, t = q.decide(slots, k, policy)
        else:
            i, t = split(h, k, policy == "capacity")
        cells, extra, changes = Counter(), 0, 0
        if k == 1 and isolate(h, (i, t)) != (i, t):
            extra, changes = 1, size
        for yes in [False, True]:
            x = kernel.counts(q.update(masks, i, t, yes))
            nxt = pack(x)
            if policy != q.BASE:
                nxt = tuple(sorted(nxt))
            child, delta, edits = sub(nxt, k-1)
            cells.update(child)
            extra += delta
            changes += edits
        return cells, extra, changes

    cells, extra, changes = sub(((1 << n)-1,)*n, steps)
    assert sum(s*c for s, c in cells.items()) == factorial(n)
    count = sub.cache_info().currsize
    sub.cache_clear()
    return dict(cells=dict(sorted(cells.items())), extra=extra, changes=changes, states=count)


if __name__ == "__main__":
    import json
    engine = q.Histograms()
    for name, method in [("capacity", "capacity"), ("sorted", "sorted"), ("median", q.BASE)]:
        print(json.dumps({name: census(engine, 12, 29, method)}), flush=True)
