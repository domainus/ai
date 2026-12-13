"""Job requirements are columns. Each provisioned worker runs every job type it supports."""
import numpy as np
from random import Random

from .domain import seed


def pool(key, budget, mult=5, group=5, jitter=0, slack=0, kind=0):
    rng = Random(key)
    n = budget*group
    workers = [list(range(i*group, (i+1)*group))+rng.sample(range(n), slack) for i in range(budget)]
    for i in range((mult-1)*budget):
        r = max(2, group+rng.randint(-jitter, jitter)+slack)
        if kind == 0:
            choices = range(n)
        elif kind == 1:
            choices = list(range(n-group))+rng.sample(range(n-group, n), 2)
        elif kind == 2:
            choices = [u+g*group for g in rng.sample(range(budget), 2) for u in range(group)]
        else:
            raise ValueError("unknown pool topology")
        workers.append(rng.sample(choices, r))
    rng.shuffle(workers)
    matrix = np.zeros((len(workers), n), bool)
    for i, types in enumerate(workers):
        matrix[i, types] = True
    return matrix[:, rng.sample(range(n), n)]


def check(matrix, limit, result):
    return (len(result) <= limit and all(type(i) is int and 0 <= i < len(matrix) for i in result)
            and bool(np.asarray(matrix)[list(result)].any(axis=0).all()))


def candidates(n):
    rng = Random(400)
    hand = [[1., 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 10, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 10, 0, 0, 0, 0]]
    return np.array(hand+[[rng.randint(1, 4), rng.randint(-2, 3), rng.randint(-2, 3),
                           rng.randint(-2, 3), rng.randint(-2, 2), rng.choice([0, 0, 20]),
                           rng.randint(-2, 3), rng.randint(-3, 2), rng.randint(-2, 3),
                           rng.randint(-2, 3)] for _ in range(n-4)])


def scale(x):
    return x/np.maximum(x.max(1)[:, None], 1e-6)


def run(matrix, budget, weights, key):
    """Score all remaining workers, including one job sampled from the least flexible."""
    rng = np.random.default_rng(key)
    r, m, n = matrix.shape
    left = np.ones((r, n), bool)
    picks = []
    cover, volume = matrix.sum(1), matrix.sum(2)
    for _ in range(budget):
        low = np.min(np.where(left, cover, n+100), 1)
        rare = np.argmin(np.where(left, cover+rng.random((r, n))*.4, n+100), 1)
        rem = matrix & left[:, None, :]
        gain = rem.sum(2)
        rarest = rem[np.arange(r), :, rare]
        scarce = (rem & (cover[:, None, :] == low[:, None, None])).sum(2)
        tot = (rem/np.maximum(cover[:, None, :], 1)).sum(2)
        tight = (rem/np.maximum(cover[:, None, :], 1)**2).sum(2)
        worth = (rem*cover[:, None, :]).sum(2)
        x = np.stack([scale(gain), scale(scarce), scale(tot), scale(tight), scale(worth),
                      rarest, scale(volume), scale(volume-gain), gain/np.maximum(1, volume),
                      scale(tot**2/np.maximum(1, gain))], axis=2)
        score = (x*weights).sum(2)
        j = np.argmax(np.where(gain > 0, score+rng.random((r, m))*.00001, -1e8), axis=1)
        picks.append(j)
        left &= ~matrix[np.arange(r), j]
    return ~left.any(1), left.sum(1), np.array(picks).T


def table(matrix, budget, weights):
    return np.array([run(matrix, budget, v, j)[0] for j, v in enumerate(weights)])


def program_panel(budget, m, n, tag):
    tasks = np.array([pool(seed(tag, i), budget, 5, 5, 2, 0, i % 3) for i in range(n)])
    return table(tasks, budget, candidates(m))
