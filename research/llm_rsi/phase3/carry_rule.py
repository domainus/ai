"""One-step classifiers and a shared operator that can precondition its own update."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from . import scope_task as task
from .lesson_train import likelihood


@dataclass(frozen=True)
class School:
    a: np.ndarray
    b: np.ndarray
    x: np.ndarray
    z: np.ndarray


def school(key, folds, n, count):
    """A new random crosswalk. Only the two old lists are paired by position."""
    rng = np.random.default_rng(task.seed("crosswalk", key, n))
    pool = task.split()[list(folds)].ravel()
    if n < 2 or 2*n > len(pool) or len(np.unique(pool)) != len(pool):
        raise ValueError("need two disjoint vocabularies")
    roles = rng.permuted(np.broadcast_to(pool, (count, len(pool))), axis=1)[:, :2*n]
    aliases = task.enc.ALIASES
    old = rng.integers(aliases, size=roles.shape)
    new = (old + rng.integers(1, aliases, size=roles.shape)) % aliases
    ids = task.storage()
    a, b = np.split(ids[roles*aliases + old], 2, axis=1)
    x, z = np.split(ids[roles*aliases + new], 2, axis=1)
    left, right = (rng.permuted(np.broadcast_to(np.arange(n), a.shape), axis=1)
                   for _ in range(2))
    def order(v, index):
        return np.take_along_axis(v, index, axis=1)
    return School(a, b, order(x, left), order(z, right)), order(right.argsort(axis=1), left)


def answers(y, key, eps):
    n = y.shape[1]
    if n != 8 or not 0 <= eps < .5:
        raise ValueError("three-bit practice only")
    mask = ((np.arange(n) >> np.arange(3)[:, None]) & 1).astype(bool)
    sets = np.broadcast_to(mask, y.shape + mask.shape)
    rng = np.random.default_rng(task.seed("cross-sql", key))
    bits = task.insert(y, sets) ^ (rng.random(y.shape + (3,)) < eps)
    return likelihood(mask[None], bits.reshape(-1, 3), eps).reshape(*y.shape, n), bits


def tr(x):
    return x.swapaxes(-1, -2)


def center(x):
    return x - x.mean(axis=-2, keepdims=True)


def scores(p, tables, vectors):
    # At zero weights the one-example-per-class ascent gradient is centered.
    def head(old, new):
        weights = p @ tr(center(vectors[old]))
        return vectors[new] @ weights
    return head(tables.a, tables.x), head(tables.b, tables.z)


def gradient(p, vectors, lesson):
    """Gradient of the sum of row log likelihoods, treating P as unconstrained."""
    tables, obs = lesson
    u, v = scores(p, tables, vectors)
    left, right = (softmax(12*s, axis=-1) for s in (u, v))
    prob = left @ tr(right)
    hit = np.exp(obs)
    d = hit / (prob*hit).sum(-1, keepdims=True) - 1/prob.sum(-1, keepdims=True)
    def pull(q, f, a, x):
        z = q * (f - (q*f).sum(-1, keepdims=True))
        return tr(vectors[x]) @ (z @ center(vectors[a]))
    mat = pull(left, d @ right, tables.a, tables.x) + pull(right, tr(d) @ left, tables.b, tables.z)
    return 12*mat.sum(axis=0)


def unit(x):
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm == 0:
        raise ArithmeticError("no usable direction")
    return x / norm


def sym(x):
    return .5*(x + x.T)


def axis(x):
    return unit(sym(x) - np.eye(len(x))*(np.trace(x)/len(x)))


def weight(log):
    values, basis = np.linalg.eigh(log)
    return np.sqrt(len(log))*unit((basis*np.exp(values - values[-1])) @ basis.T)


def multiplier(gap):
    """Arithmetic mean divided by the logarithmic mean. Argument is log ratio."""
    x = .5*np.asarray(gap)
    return np.divide(x, np.tanh(x), out=np.ones_like(x), where=x != 0)


def direction(log, h, power=1):
    values, basis = np.linalg.eigh(log)
    gain = multiplier(values[:, None] - values[None, :])**power
    return axis(basis @ (gain * (basis.T @ h @ basis)) @ basis.T)


def join(left, right):
    """A pair of assignments to temporary classes defines the new DDL."""
    a, b = task.decode(left), task.decode(right)
    return np.take_along_axis(b.argsort(axis=-1), a, axis=-1)
