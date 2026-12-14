"""A verifier writes one bit per candidate. Transfer only these bits to a new solver."""

from dataclasses import dataclass
from functools import lru_cache
import json

import numpy as np
import torch
from torch import nn

from . import radius, xor as x
from .domain import HERE,seed


@lru_cache(None)
def demo():
    return np.array(json.loads((HERE/"radius-reset-9183.json").read_bytes())["demo"])


@lru_cache(None)
def bank():
    return radius.bank("first")


def cues(c, basis):
    if basis is None:
        return c
    return np.column_stack((c, np.tanh(.5 * (c @ basis.T))))


@dataclass
class Model:
    basis: np.ndarray | None
    mu: np.ndarray
    scale: np.ndarray
    net: nn.Module

    def predict(self, c):
        with torch.no_grad():
            z = (cues(c, self.basis) - self.mu) / self.scale
            return self.net(torch.from_numpy(z.astype(np.float32)))[:, 0].numpy()


def fit(key, c, label, basis, epochs=6):
    """Always a cold start. No retained optimizer, scores or proposal traces."""
    if len(c) != len(label) or c.ndim != 2 or label.ndim != 1:
        raise ValueError("lessons")
    a = cues(c, basis)
    mu, scale = a.mean(0), a.std(0) + .02
    data = torch.tensor((a-mu)/scale, dtype=torch.float32)
    target = torch.tensor(label, dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed("suffix", key) % 2**63)
        net = nn.Sequential(nn.Linear(data.shape[1], 64), nn.SiLU(),
                            nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=.005)
        for _ in range(epochs):
            for u in torch.randperm(len(data)).split(512):
                loss = nn.functional.binary_cross_entropy_with_logits(net(data[u])[:, 0], target[u])
                opt.zero_grad()
                loss.backward()
                opt.step()
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ArithmeticError("invalid learner")
    return Model(basis, mu, scale, net.eval())


@dataclass
class Agent:
    fixed: np.ndarray
    model: Model | None = None
    gain: float = 0.

    def scores(self, c):
        score = c @ self.fixed
        if self.model is not None:
            score += self.gain * self.model.predict(c)
        return score


@dataclass
class Trials:
    hit: np.ndarray
    moves: np.ndarray
    states: int
    actions: int


def play(a, h, agent, key):
    """Single attempts. Branching and stopping do not shift the next row's tape."""
    a = x.matrices(a)
    b, n = a.shape
    if not 1 <= h <= n*(n-1) or not (x.inspect(a)[0] == h).all():
        raise ValueError("task depth")
    rows = a.copy()
    trace = np.full((b, h), -1, np.int32)
    alive = np.arange(b)
    rng = np.random.default_rng(seed("suffix-play", key))
    states = actions = 0
    for t in range(h):
        if not len(alive):
            break
        _, s, f = x.inspect(rows, True)
        i, j = np.nonzero(s == 1)
        states += len(rows)
        actions += len(i)
        score = np.full(s.shape, -np.inf)
        if len(i):
            scores = agent.scores(f[i, j])
            if not np.isfinite(scores).all():
                raise ArithmeticError("solver logits")
            score[i, j] = scores + rng.gumbel(size=(b, 4*n))[alive[i], j]
        keep = (s == 1).any(1)
        rows, alive = rows[keep], alive[keep]
        if len(alive):
            move = score[keep].argmax(1)
            trace[alive, t] = move
            x.step(rows, move)
    if not (rows == x.identity(n)).all():
        raise ArithmeticError("nonterminal solution")
    hit = np.zeros(b, bool)
    hit[alive] = True
    return Trials(hit, trace, states, actions)


def verify(rows, trials, opening=None, start=None):
    """Independent coefficient replay, including the proposed first gate if supplied."""
    n = rows.shape[1]
    h = trials.moves.shape[1] + int(opening is not None)
    for i in np.flatnonzero(trials.hit):
        word = trials.moves[i]
        if opening is not None:
            word = [opening[i], *word]
        target = rows[i if start is None else start[i]]
        if not x.check(target, h, x.program(n, word)):
            raise ArithmeticError("invalid certificate")
    return int(trials.hit.sum())
