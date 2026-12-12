"""A query partition on ordered row slots. Only the sampler receives the current coins."""

from dataclasses import dataclass

import numpy as np

from .design import LABEL, SLOTS, UNIT, route


def orders(stream, n):
    return stream.permuted(np.tile(LABEL, (n, 1)), axis=1)


def priority(guess):
    if (guess.ndim != 2 or guess.shape[1] != 8 or guess.dtype != np.uint8 or
            not (np.sort(guess, axis=1) == LABEL).all()):
        raise ValueError("expected label permutations")
    return guess[:, (LABEL[:, None]+LABEL) % 8].reshape(-1, 8)


def mode(scores, order):
    ranks = np.take_along_axis(scores, order, axis=1).argmax(1)
    return order[np.arange(len(scores)), ranks]


def roles(post, guess, arm):
    order = priority(guess)
    if arm in ("nominal", "solo"):
        return order[:, 0], order[:, -1], order[:, 1]
    if arm == "static":
        post = np.ones_like(post)
    missing = np.repeat(post[::8], 8, axis=0)
    a = mode(post, order)
    w = mode(np.where(a[:, None] == LABEL, -1, missing), np.repeat(guess, 8, axis=0))
    outside = (a[:, None] != LABEL) & (w[:, None] != LABEL)
    h = mode(np.where(outside, -(post+missing), -(1 << 48)), order)
    return a, w, h


def layout(kind, post, a, w):
    slots = np.tile(SLOTS, len(post)//8)
    if kind in ("broad", "adaptive"):
        broad = np.ones(len(slots), bool)
        if kind == "adaptive":
            row = np.arange(len(slots))
            total = post[row, a]+post[row//8*8, w]
            broad = 5*total < 4*post.sum(1)
        sixes = np.where(slots == 216, 1, np.where(slots == 192, 4, 0))
        sevens = (slots-6*sixes)//7
        counts = np.where(broad, sevens+sixes, slots//2)
        rows = np.repeat(np.arange(len(slots)), counts)
        index = np.arange(len(rows))-(counts.cumsum()-counts)[rows]
        widths = np.where(broad[rows], 6+(index < sevens[rows]), 2)
    else:
        n = {"wide": 8, "pair": 2, "triple": 3, "singleton": 1, "native": 8}[kind]
        rows = np.repeat(np.arange(len(slots)), slots//n)
        widths = np.full(len(rows), n)
    return rows, widths.astype(np.uint8)


@dataclass(frozen=True)
class Queries:
    rows: np.ndarray
    widths: np.ndarray
    h: np.ndarray

    def __post_init__(self):
        if (self.rows.ndim != 1 or not len(self.rows) or self.rows.dtype.kind not in "iu"
                or not (self.rows.shape == self.widths.shape == self.h.shape)
                or self.widths.dtype != np.uint8 or self.h.dtype != np.uint8
                or (self.rows < 0).any() or (self.rows % 8 == 0).any()
                or (self.widths < 1).any() or (self.widths > 8).any() or (self.h > 7).any()):
            raise ValueError("invalid or unexposed query")

    @property
    def starts(self):
        return np.cumsum(self.widths, dtype=np.int64)-self.widths

    @property
    def index(self):
        return np.repeat(np.arange(len(self.widths)), self.widths)


def sample(arm, g, post, guess, stream, *, log_mass=False):
    """Flat shuffled actions, optionally with the prior one-slot marginal for each."""
    kind = route(arm, g)
    if (kind == "native" or post.shape != (8*len(guess), 8) or post.dtype != np.int64
            or (post < 0).any() or not (post.sum(1) == UNIT*max(1, g-1)**2).all()):
        raise ValueError("wrong policy or ticket grid")
    a, w, h = roles(post, guess, arm)
    rows, widths = layout(kind, post, a, w)
    a, w, h = a[rows], w[rows], h[rows]
    if arm == "rotor":
        rank = orders(stream, len(rows))[:, :3]
        a, w, h = guess[rows[:, None]//8, rank].T
    query = Queries(rows, widths, h)
    actions = np.empty(1440*len(guess), np.uint8)
    mass = np.empty((len(rows), 8)) if log_mass else None
    denom = 64*g*g
    starts = query.starts
    for n in np.unique(widths).tolist():
        ix = np.flatnonzero(widths == n)
        count = len(ix)
        x, y, z = a[ix], w[ix], h[ix]
        if n == 1:
            coin = stream.integers(2*denom, size=count)
            labels = np.where(coin < denom-1, x, z)[:, None]
        elif n in (2, 3):
            labels = np.column_stack((z, x, y))
            if n == 2:
                # Omit a uniformly chosen role.
                toss = stream.integers(3, size=count)
                labels = labels[LABEL[:3] != toss[:, None]].reshape(-1, 2)
            repeat = stream.integers(denom, size=count) == 0
            labels[repeat] = z[repeat, None]
        else:
            pool = guess[rows[ix]//8]
            pool = pool[pool != z[:, None]].reshape(-1, 7)
            take = stream.permuted(pool, axis=1)[:, :min(n-1, 6)]
            labels = np.column_stack([z]*(n-take.shape[1])+[take])
        labels = stream.permuted(labels, axis=1)
        actions[starts[ix, None]+np.arange(n)] = labels
        if log_mass:
            if n == 1:
                p = (denom-1)/(2*denom)
                mass[ix] = p*(x[:, None] == LABEL)+(1-p)*(z[:, None] == LABEL)
            elif n in (2, 3):
                p = (denom-1)/(3*denom)
                mass[ix] = (p*((x[:, None] == LABEL) | (y[:, None] == LABEL))
                            +(1-2*p)*(z[:, None] == LABEL))
            else:
                p = (2 if n == 8 else 1)/n
                mass[ix] = np.where(z[:, None] == LABEL, p, (1-p)/7)
    return query, actions, mass
