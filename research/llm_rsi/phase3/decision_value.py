"""Finite value of selecting which binary experiment to run next."""
from functools import lru_cache
from itertools import combinations
import json

import numpy as np

from . import clash, intervene, root_value as z
from .domain import HERE, seed
from .pilot import digest


def frontier(probes, returns, depth):
    q, u = np.asarray(probes), np.asarray(returns)
    if (q.ndim != 2 or u.ndim != 2 or not q.size or not u.size or len(q) != len(u)
            or q.dtype != bool or u.dtype.kind not in "iu" or u.min() < 0
            or int(u.max())*len(u) >= 2**62 or not 0 <= depth <= min(16, q.shape[1])):
        raise ValueError("invalid finite decision table")
    u = u.astype(np.int64)

    @lru_cache(None)
    def terminal(states):
        values = u[list(states)].sum(0)
        return int(values.max()), int(values.argmax())

    @lru_cache(None)
    def plan(states, k):
        if not k:
            return terminal(states)
        best = terminal(states)
        for j, answers in enumerate(q[list(states)].T):
            if answers.all() or not answers.any():
                continue
            low, high = [plan(tuple(i for i, ans in zip(states, answers) if ans == b), k-1)
                         for b in (False, True)]
            if low[0]+high[0] > best[0]:
                best = low[0]+high[0], [j, low[1], high[1]]
        return best

    states = tuple(range(len(u)))
    rows = []
    for k in range(depth+1):
        def fixed(schedule):
            codes = q[:, schedule] @ (1 << np.arange(k))
            return sum(terminal(tuple(np.flatnonzero(codes == i)))[0] for i in range(2**k))
        schedules = combinations(range(q.shape[1]), k)
        total, tree = plan(states, k)
        score, schedule = max((fixed(seq), seq) for seq in schedules)
        rows.append(dict(depth=k, adaptive=total, tree=tree, fixed=score, schedule=list(schedule)))
    return rows


def retrospective():
    d = json.loads((HERE/"root-value-7003.json").read_bytes())
    probes, rewards, fast = [], [], []
    for j, row in enumerate(d["rows"]):
        task = intervene.build(seed(z.KEY, "structure", j), True)
        raw = clash.signals(task)
        order = sorted(range(len(raw)), key=lambda i: (-raw[i, 0], raw[i, 3]))
        hits = np.array(row["hits"])[:, :, order[:6]]
        fast.extend(hits[:, :, 0])
        for i, x in enumerate(hits):
            probes.append(x[[1, 3, 5]].ravel() >= 8)
            rewards.append(np.delete(hits, i, axis=0).sum((0, 1)))
    return dict(source=digest(d["rows"]), fast=z.s.measure(fast, z.SIZES),
                unit=len(rewards)*11*len(z.SIZES)*z.ATTEMPTS,
                rows=frontier(probes, rewards, 3))


if __name__ == "__main__":
    print(json.dumps(retrospective(), sort_keys=True, allow_nan=False))
