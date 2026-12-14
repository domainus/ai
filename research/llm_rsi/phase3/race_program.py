"""One recombiner. Given paired tests of 16 triples, return any of the 64."""

import numpy as np

from .race_grid import CROSS

N = 4
OA = CROSS[(CROSS[:, 0]+CROSS[:, 1]) % N == CROSS[:, 2]]
# Rows are the trials carrying the same fragment as a candidate.
ALIGN = np.stack([np.argsort((OA[:, j] != np.arange(N)[:, None]), kind="stable")[:, :N]
                  for j in range(3)])
MAPPING = np.stack([np.argmax(np.all(OA == code, 1)) if np.any(np.all(OA == code, 1))
                    else -1 for code in CROSS])


def indices(rng, size):
    # The first sixteen rows are the experiment. Scatter winners back to actual triples.
    perm = rng.random((size, 3, N)).argsort(axis=-1)
    labels = sum(v*perm[:, j, CROSS[:, j]] for j, v in enumerate((16, 4, 1)))
    return labels, labels[:, MAPPING >= 0]


def centered(x):
    x = x-x.mean(1, keepdims=True)
    return x/np.maximum(np.abs(x).mean(1, keepdims=True), 1e-12)


def channels(y):
    # A public pilot can have variable difficulty, ties or no signal.
    if y.ndim != 3 or y.shape[1] != 16 or not np.isfinite(y).all():
        raise ValueError("expected 16 paired observations")
    rank = np.sign(y[:, :, None, :]-y[:, None, :, :]).mean(2)
    best = (y == y.max(1, keepdims=True)).astype(float)
    return np.stack([centered(y.mean(2)), centered(rank.mean(2)), centered(best.mean(2))], 2)


def design(y):
    # Each scoring channel has its own eight instructions. No true unprobed labels.
    x = channels(y.astype(float))
    marg = x[:, ALIGN].mean(3)
    residual = x-sum(marg[:, j, OA[:, j]] for j in range(3))
    spread = x[:, ALIGN].std(3)
    dev = np.abs(residual[:, ALIGN]).mean(3)
    main = np.stack([marg[:, j, CROSS[:, j]] for j in range(3)], 2)
    mean = main.sum(2)
    measured = MAPPING >= 0
    direct = x[:, MAPPING] * measured[None, :, None]
    novelty = residual[:, MAPPING] * measured[None, :, None]
    features = [direct, np.broadcast_to(measured[None, :, None], mean.shape).astype(float),
                mean, novelty, main.min(2), main.max(2),
                sum(spread[:, j, CROSS[:, j]] for j in range(3)),
                sum(dev[:, j, CROSS[:, j]] for j in range(3))]
    return np.stack(features, 3).reshape(len(y), len(CROSS), -1)


def rule(*instructions):
    w = np.zeros((3, 8))
    for channel, term, value in instructions:
        w[channel, term] = value
    return w.ravel()


G0 = rule((0, 0, 1), (0, 1, 1))
FIXED = {"g0": G0, "rank": rule((1, 0, 1), (1, 1, 1)), "top": rule((2, 0, 1), (2, 1, 1)),
         "add": rule((0, 2, 1)), "votes": rule((2, 2, 1)), "ordinal": rule((1, 2, 1)),
         "ridge": rule((0, 2, 1), (0, 3, .3))}


def choose(x, labels, rulebook):
    # If all trials tie, defer to row-major order in the randomized coordinates.
    score = x @ np.asarray(rulebook).T
    index = np.round(score, 10).argmax(1)
    return np.take_along_axis(labels, index, axis=1)


def variations(w, noise, radius):
    if w.shape != (24,) or noise.shape != (3, 3, 8):
        raise ValueError("three code blocks with three alternatives each")
    base = w.reshape(3, 8)
    offsets = noise/np.linalg.norm(noise, axis=2, keepdims=True)
    edits = np.concatenate((base[:, None], base[:, None]+radius*offsets), 1)
    return np.concatenate([edits[j, CROSS[:, j]] for j in range(3)], axis=1)
