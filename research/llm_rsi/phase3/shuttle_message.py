"""Token path messages on the relaxed event graph."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Factor:
    first: np.ndarray
    last: np.ndarray
    a: np.ndarray
    c: np.ndarray
    rank: np.ndarray
    layers: list
    count: int
    choices: np.ndarray
    indices: np.ndarray

    def pass_once(self, message):
        weights = np.exp(message.reshape(-1, 2)[:, ::-1].reshape(-1))
        prefix, suffix = np.zeros((2, self.count))
        prefix[self.first] = suffix[self.last] = 1.
        a, c = self.a, self.c
        for i in self.layers:
            np.add.at(prefix, c[i], prefix[a[i]]*weights[i])
        for i in reversed(self.layers):
            np.add.at(suffix, a[i], suffix[c[i]]*weights[i])
        other = prefix[a]*suffix[c]
        through = other*weights
        # A high-mass edge can lose its tiny tail on subtraction.
        # Recompute the exceptional rows by summing only their rivals.
        total = np.bincount(self.rank, through)[self.rank]
        rest = total-through
        for i in np.flatnonzero((rest < total*1e-8) & (self.choices > 1)):
            rest[i] = through[(self.rank == self.rank[i]) & (self.indices != i)].sum()
        return (np.log(np.maximum(other, 1e-290)) -
                np.log(np.maximum(rest, 1e-290))).clip(-10, 10)

    @classmethod
    def build(cls, tab, width):
        t = tab.task
        token, site = t.facts.T
        dist = abs(site//width-token//width) + abs(site%width-token%width)
        if np.max(dist) > 38:
            raise ValueError("path too long for this pilot")
        a = tab.ops[:, :2].reshape(-1)
        c = tab.ops[:, 2:].reshape(-1)
        if not np.all(dist[c] == dist[a]+1):
            raise ValueError("nonmonotone")
        _, rank, n = np.unique(token[a]*t.cells+dist[a], return_inverse=True, return_counts=True)
        order = dist[a].argsort()
        layers = np.split(order, np.flatnonzero(np.diff(dist[a][order]))+1)
        return cls(t.first, t.last, a, c, rank, layers, len(token), n[rank], np.arange(len(rank)))

    def solve(self, cycles=4, damping=.4):
        message = np.zeros(len(self.a))
        xs = []
        for _ in range(cycles):
            message += damping*(self.pass_once(message)-message)
            xs.append(message.reshape(-1, 2).copy())
        return np.array(xs)
