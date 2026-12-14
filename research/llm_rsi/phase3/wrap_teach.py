"""Fit a teacher from paired suffixes. The price only chooses future actions."""

from dataclasses import dataclass

import numpy as np

from . import wrap as w
from .domain import seed

HAND = {
    "flat": w.linear(), "size": w.linear(A=-1), "separate": w.linear(C=-1),
    "relation": w.linear(P=-1), "guard": w.linear(I=40, C=-4, P=-1),
    "diag": w.linear(I=40, Q=-4, P=-1), "short": w.linear(I=40, A=-1, C=-2, P=-1),
    "sparse": w.linear(I=40, T=-3, P=-1, S=-.5),
    "keep": w.linear(M=1), "duo": w.linear(L=2, M=2, C=-1, X=2, P=-1),
}
G0 = HAND["size"]


@dataclass
class Exam:
    n: int
    deck: np.ndarray
    forced: np.ndarray
    index: np.ndarray
    work: np.ndarray

    def run(self, teacher, sample=0, key=None):
        play = w.play(self.n, self.deck, teacher, self.forced, sample=sample, key=key)
        side = np.arange(len(self.index))
        x = play.x[side, self.index]
        gap = np.diff(play.length.reshape(-1, 2), axis=1).ravel()
        return x.reshape(-1, 2, w.D), gap, play


def offer(n, key, count, pilot, h=10, m=64):
    deck = w.series(n, key, count, h, m)
    history = w.play(n, deck, pilot)
    rng = np.random.default_rng(seed("forks", key))
    i = (rng.random((count, h))*(history.info[:, :, 2] >= 2)).argmax(1)
    a = np.arange(count)
    if m < 2:
        raise ValueError("need at least two options")
    forced = np.where(np.arange(h) < i[:, None], history.pick, -1).repeat(2, 0)
    forced[np.arange(2*count), i.repeat(2)] = history.info[a, i, :2].ravel()
    if np.any(history.info[a, i, 1] < 0):
        raise ArithmeticError("missing paired choices")
    return Exam(n, deck.repeat(2, 0), forced, i.repeat(2), history.work)


def fit(x, y, terms=(), penalty=.05):
    """Ridge on sibling differences. Every price is applied to one state at a time."""
    table = x.reshape(-1, w.D)
    center = table.mean(0)
    scale = np.maximum(.2, table.std(0))
    z = (x-center)/scale
    design = z[:, 1]-z[:, 0]
    if len(terms):
        i, j = np.asarray(terms).T
        extra = z[:, :, i]*z[:, :, j]
        design = np.column_stack([design, extra[:, 1]-extra[:, 0]])
    a = design.T@design/len(x)
    theta = np.linalg.solve(a+penalty*np.eye(len(a)), design.T@y/len(x))
    out = w.linear()
    out[0] = theta[:w.D]/scale
    for (i, j), price in zip(terms, theta[w.D:], strict=True):
        v = price/(scale[i]*scale[j])
        out[1+min(i, j), max(i, j)] += v
        out[0, i] -= v*center[j]
        out[0, j] -= v*center[i]
    return out
