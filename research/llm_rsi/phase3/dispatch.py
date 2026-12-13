"""Realized interventions on a fixed noisy list schedule."""
from dataclasses import dataclass
from random import Random

import numpy as np

from . import schedule as s
from .domain import seed

N = s.JOBS
IDEAL = sum(s.RUNTIME)
CUES = "DTWLEPRACGSHYB"


@dataclass
class Draft:
    ready: s.Ready
    times: list
    priority: list
    key: int
    length: int
    plan: list

    @classmethod
    def build(cls, dag, profile, key):
        ready = s.Ready(dag)
        times = [profile[j] for j in ready.types]
        priority = [0]*len(times)
        for u in ready.backward:
            priority[u] = times[u]+max((priority[v] for v in ready.children[u]), default=0)
        length, plan = ready.dispatch(times, priority, Random(key))
        return cls(ready, times, priority, key, length, plan)

    def try_edit(self, index):
        """Promote or defer one job whenever eligible. Hold every jitter draw fixed."""
        if not 0 <= index < 2*N:
            raise ValueError("unknown repair")
        priority = self.priority.copy()
        priority[index % N] = 1000 if index < N else -1000
        return self.ready.dispatch(self.times, priority, Random(self.key))

    def restart(self, j):
        return self.ready.dispatch(self.times, self.priority, Random(seed(self.key, "restart", j)))

    def features(self):
        """Observe only the draft. No rollout of any alternative list."""
        t = np.array(self.times)
        start, worker = np.array(self.plan).T
        end = t + start
        finish = np.zeros(s.WORKERS, dtype=int)
        np.maximum.at(finish, worker, end)
        release = np.zeros(N, dtype=int)
        for u, children in enumerate(self.ready.children):
            for v in children:
                release[v] = max(release[v], end[u])
        tail = np.array(self.priority)
        wait = start-release
        # Promoting matters only if we waited. Deferring requires an unscheduled rival.
        rival = (release[None, :] <= start[:, None]) & (start[:, None] < start[None, :])
        active = np.concatenate([wait > 0, rival.any(axis=1)])
        competition = rival.sum(axis=1)
        last = end == finish[worker]
        children = np.array(list(map(len, self.ready.children)))
        gap = self.length-start-tail
        remaining = self.length-end
        base = np.column_stack([t/12, start/IDEAL, np.minimum(1, wait/12), last, end/self.length,
                                tail/IDEAL, release/IDEAL, finish[worker] == self.length,
                                np.minimum(1, competition/6), 1/(1+gap), 1/(1+remaining),
                                np.minimum(1, children/4), np.full(N, min(1, (self.length-IDEAL)/4)),
                                np.ones(N)])
        # Keep both signs of the intervention distinct, including a separate intercept.
        assert base.shape == (N, len(CUES)) and np.all(gap >= 0)
        return np.concatenate([base, base]), active


def practice(key):
    profile = Random(seed(key, "durations")).sample(s.RUNTIME, s.TYPES)
    return Draft.build(s.block(seed(key, "job")), profile, seed(key, "draft"))


def evaluate(key):
    """Full public response table for development, with no learner access by default."""
    d = practice(key)
    x, active = d.features()
    changes = np.array([d.try_edit(i)[0] for i in range(2*N)])
    assert (changes[~active] == d.length).all()
    restart = [d.restart(i)[0] for i in range(3)]
    return x, active, d.length, changes, min(d.length, *restart)
