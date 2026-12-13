"""A test chooser labels its own committee's unresolved decisions."""
from dataclasses import dataclass
from math import lcm
from random import Random

import numpy as np

from . import inquiry_rule as rule
from .domain import seed
from .schedule import matching

ITEMS = 32
LABELS = 6
CANDIDATES = 7
TYPES = 9
CASES = 96


def revise(base, patch):
    w = np.array(base)+np.array(patch)
    w[0] = np.clip(w[0], 12, 36)
    w[1:] = np.clip(w[1:], -9, 9)
    return tuple(map(int, w))


def exercise(key):
    """Sample a public catalog from an incomplete calibration."""
    rng = Random(key)
    n = TYPES
    replies = []
    size, decode = matching(n, replies)
    while size > 3*CASES:
        # Two different feasible profiles supply one informative comparison.
        a, b = map(decode, rng.sample(range(size), 2))
        i = rng.choice([j for j in range(n) if a[j] != b[j]])
        t = rng.randrange(min(a[i], b[i]), max(a[i], b[i]))
        new = replies+[(i, t, rng.choice((False, True)))]
        count, rank = matching(n, new)
        if count < CASES:
            new[-1] = (i, t, not new[-1][2])
            count, rank = matching(n, new)
        replies, size, decode = new, count, rank
    return np.array([decode(j) for j in rng.sample(range(size), CASES)], dtype=int)


@dataclass(frozen=True)
class Offer:
    # choices maps each teacher hypothesis to its preferred first test, in public order.
    choices: tuple
    tests: tuple


def offer(profiles, programs):
    rows, n = profiles.shape
    h = np.array([np.bincount(col, minlength=n+1)[1:] for col in profiles.T])
    x, actions = rule.features(h, (rows-1).bit_length())
    pick = (x @ np.array(programs).T).argmax(0)
    tests = tuple(sorted(set(map(tuple, actions[pick].tolist()))))
    choices = tuple(tests.index(tuple(a)) for a in actions[pick])
    return Offer(choices, tests)


def leaf_sizes(profiles, programs):
    """Follow every profile through every proposed planner, grouping equal transcripts."""
    m, n = profiles.shape
    height = (m-1).bit_length()
    width = len(programs)
    group = np.broadcast_to(np.arange(width)[:, None], (width, m))
    programs = np.asarray(programs)
    result = []
    for remaining in range(height, 0, -1):
        _, index, node = np.unique(group.ravel(), return_index=True, return_inverse=True)
        owner = index//m
        node = node.reshape(width, m)
        code = node[:, :, None]*n*n+np.arange(n)*n+profiles-1
        h = np.bincount(code.ravel(), minlength=len(index)*n*n).reshape(-1, n)
        x, acts = rule.features(h, remaining)
        source = acts[:, 0]//n
        scores = (x * programs[owner[source]]).sum(axis=1)
        best = np.full(len(index), -2**50, dtype=np.int64)
        np.maximum.at(best, source, scores)
        winners = np.flatnonzero(best[source] == scores)
        # Scores use first maximum. Pad any already solved node with a constant test.
        first, offsets = np.unique(source[winners], return_index=True)
        i, t = np.zeros(len(index), int), np.full(len(index), n)
        i[first], t[first] = acts[winners[offsets]].T
        bits = profiles[np.arange(m), i[node] % n] <= t[node]+1
        group = 2*node+bits
        result.append(np.bincount(group.ravel())[group])
    return np.stack(result)


def values(sizes, key, weak):
    """Same objective for full and sparse supervision, with a small early-success bonus."""
    m = sizes.shape[-1]
    sample = Random(key).sample(range(m), 4) if weak else range(m)
    unit = lcm(*range(1, m+1))
    reward = [0]+[unit//i for i in range(1, m+1)]
    out = []
    for path in sizes.transpose(1, 0, 2):
        counts = [sum(reward[row[j]] for j in sample) for row in path]
        out.append(counts[-1]*(1+m*len(path))+sum(counts))
    return out


class Bench:
    """An assay executes every proposed policy. Only one bit and abstention can return."""
    def __init__(self, jobs, slate, offers, key):
        self.jobs, self.slate, self.offers, self.key = jobs, slate, offers, key
        self.replies = []

    def ask(self, i, t, weak):
        if not 0 <= i < len(self.jobs) or not 0 <= t < len(self.offers[i].tests):
            raise ValueError("out of range")
        if any(j == i for j, *_ in self.replies) or len(self.replies) >= LABELS:
            raise ValueError("question repeated or exhausted")
        sizes = leaf_sizes(self.jobs[i], self.slate)
        scores = values(sizes, seed(self.key, "response", i), weak)
        side = [x < t for x in self.offers[i].choices]
        # Compare mean values of programs on either side of the proposed cut.
        gain = len(scores)*sum(s for s, left in zip(scores, side) if left)-sum(side)*sum(scores)
        answer = int(gain > 0)-int(gain < 0)
        self.replies.append((i, t, answer, len(self.offers[i].tests)))
        return answer


def select(offers, ask, actor):
    """Never inspect the jobs, their keys, the platforms or unasked outcomes."""
    loss = np.zeros(CANDIDATES, dtype=int)
    votes = np.array([o.choices for o in offers])
    active = np.ones(len(votes), dtype=bool)
    questions = []
    for remaining in range(LABELS, 0, -1):
        # Posterior mass in units of one initial candidate, with no hard elimination.
        w = np.exp2(-loss.astype(float))
        w *= CANDIDATES/w.sum()
        h = np.zeros((len(votes), CANDIDATES))
        np.add.at(h, (np.arange(len(votes))[:, None], votes), w)
        h[~active] = h[~active].sum(axis=1, keepdims=True)*np.eye(CANDIDATES)[0]
        chosen = rule.decide(h, remaining, actor)
        i, t = chosen or (int(active.argmax()), 0)
        ans = ask(i, t)
        questions.append((i, t, ans))
        if ans:
            loss += (votes[i] < t) != (ans > 0)
        active[i] = False
    return int(loss.argmin()), dict(questions=questions, errors=loss.tolist())


def teach(base, patches, actor, key, weak=False):
    slate = [base]+[revise(base, p) for p in patches]
    jobs = [exercise(seed(key, j)) for j in range(ITEMS)]
    offers = [offer(x, slate) for x in jobs]
    bench = Bench(jobs, slate, offers, key)
    idx, trace = select(offers, lambda i, t: bench.ask(i, t, weak), actor)
    trace.update(pick=idx, selected=slate[idx])
    return slate[idx], trace
