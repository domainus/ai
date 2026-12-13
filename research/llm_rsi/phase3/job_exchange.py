"""One repair of three list schedules. The fourth search tries a swap or restarts."""
from dataclasses import dataclass
from random import Random

import numpy as np

from . import schedule as s
from .dispatch import Draft, N, IDEAL
from .domain import seed

# All fields are available before the next schedule is built.
CUES = "LMGESDTAWPHCRF"
WIDTH = len(CUES)


def retime(draft, i, j):
    """Swap two job slots and find earliest starts with the new worker orders."""
    workers = [[] for _ in range(s.WORKERS)]
    for u, (t, w) in enumerate(draft.plan):
        workers[w].append((t, j if u == i else i if u == j else u))
    children = [row.copy() for row in draft.ready.children]
    degree = draft.ready.degree.copy()
    for row in workers:
        row.sort()
        for (_, a), (_, b) in zip(row, row[1:]):
            children[a].append(b)
            degree[b] += 1
    start = [0]*N
    queue = [u for u in range(N) if not degree[u]]
    length = 0
    for u in queue:
        end = start[u]+draft.times[u]
        length = max(length, end)
        for v in children[u]:
            start[v] = max(start[v], end)
            degree[v] -= 1
            if not degree[v]:
                queue.append(v)
    if len(queue) != N:
        return None
    plan = [None]*N
    for w, row in enumerate(workers):
        for _, u in row:
            plan[u] = (start[u], w)
    return length, plan


def alternatives(draft, incumbent):
    """Longer job off a latest worker. Keep only loads that could beat the incumbent."""
    start, worker = np.array(draft.plan).T
    duration = np.array(draft.times)
    ends = start+duration
    finish = np.zeros(s.WORKERS, dtype=int)
    np.maximum.at(finish, worker, ends)
    load = np.bincount(worker, duration).astype(int)
    i, j = np.where((finish[worker, None] == draft.length) &
                    (worker[:, None] != worker[None, :]) &
                    (duration[:, None] > duration[None, :]))
    gap = duration[i]-duration[j]
    other = 3-worker[i]-worker[j]
    lower = np.maximum.reduce([load[worker[i]]-gap, load[worker[j]]+gap, load[other]])
    keep = lower < incumbent
    i, j, gap, other, lower = [v[keep] for v in (i, j, gap, other, lower)]
    est = np.maximum.reduce([finish[worker[i]]-gap, finish[worker[j]]+gap, finish[other]])
    release, due = np.zeros(N, int), np.full(N, incumbent, int)
    for u, children in enumerate(draft.ready.children):
        for v in children:
            release[v] = max(release[v], ends[u])
            due[u] = min(due[u], start[v])
    # How many ticks of local precedence conflict would the two new starts cause?
    incoming = np.maximum(0, np.maximum(release[i]-start[j], release[j]-start[i]))
    outgoing = np.maximum(0, np.maximum(start[i]+duration[j]-due[j], start[j]+duration[i]-due[i]))
    lag = start[i]-start[j]
    priority = np.array(draft.priority)
    x = np.column_stack([(incumbent-lower)/4, (incumbent-est)/4, gap/6,
                         (ends[i]+ends[j])/(2*IDEAL), (start[i]+start[j])/(2*IDEAL),
                         4/(4+abs(lag)), 4/(4+abs(ends[i]-ends[j])),
                         np.clip(lag/12, -1, 1), (duration[i]+duration[j])/24,
                         (priority[i]+priority[j])/(2*IDEAL), 1/(1+incoming), 1/(1+outgoing),
                         (ends[i] == finish[worker[i]]).astype(float)+(ends[j] == finish[worker[j]]),
                         np.full(len(i), (draft.length-incumbent)/4)])
    assert x.shape == (len(i), WIDTH)
    return x, list(zip(i.tolist(), j.tolist()))


@dataclass
class Board:
    drafts: list
    moves: list
    x: np.ndarray

    @classmethod
    def build(cls, dag, profile, key):
        drafts = [Draft.build(dag, profile, k) for k in
                  (key, seed(key, "restart", 0), seed(key, "restart", 1))]
        best = min(d.length for d in drafts)
        x, moves = [], []
        for k, d in enumerate(drafts):
            a, pairs = alternatives(d, best)
            x.append(a)
            moves.extend((k, i, j) for i, j in pairs)
        return cls(drafts, moves, np.vstack(x))

    @property
    def best(self):
        return min(self.drafts, key=lambda d: d.length)

    def play(self, index):
        base = self.best
        if index is None:
            item = self.drafts[0].restart(2)
        else:
            k, i, j = self.moves[index]
            item = retime(self.drafts[k], i, j)
        return item if item and item[0] < base.length else (base.length, base.plan)


def practice(key):
    profile = Random(seed(key, "durations")).sample(s.RUNTIME, s.TYPES)
    return Board.build(s.block(seed(key, "job")), profile, seed(key, "draft"))


def hand(x):
    """Estimated load reduction first. Prefer jobs that start late."""
    return 4000*x[:, 1]+2*IDEAL*x[:, 4]
