"""Learn-to-rank update usable on its own parameter perturbations."""
import numpy as np

from .patches import Author
from .proposer import DIGIT, SIGN

CUES = "WCROFSLDBT"
BASE = np.eye(len(CUES))[0]
RIDGE = np.eye(len(CUES))[5]
COST = np.eye(len(CUES))[6]
CAP = 52


class Directions(Author):
    grammar = (SIGN, DIGIT, CUES)*3+("|",)
    distinct = (CUES,)
    window = 320

    def propose(self, key, g):
        question = f"""Write perturbation {g} for a learning algorithm that teaches graph search from interventions. A cheap public search records which variables cause failures. The learner predicts the most useful starting vertex on larger unseen graphs. This learning algorithm also learns from trials of modified learning algorithms.
Each feature is a vector increasing with evidence of utility. W correlation with wins, C correlation with saved steps, R correlation with relative rank, O votes for outright winners including ties, F wins weighted by rarity. S, L, D, B, T are the same five signals corrected for redundant features by regularized least squares. Balance useful signals. We test stepping both ways along the direction.
Write three different signed terms. Each term is a sign, digit, space, feature. End with |."""
        return self.draw(key, g, question)[1]


def unit(x):
    a = np.asarray(x, float)
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(norm).all():
        raise ArithmeticError("invalid update")
    return a/np.where(norm > 1e-10, norm, np.inf)


def directions(trace):
    rows = np.zeros((Directions.batch, len(CUES)))
    if len(trace["raw"]) != len(rows):
        raise ValueError("batch size")
    for i, line in enumerate(trace["raw"]):
        if (any(c not in ok for c, ok in zip(line, Directions.grammar, strict=True))
                or len(set(line[2:9:3])) != 3):
            raise ValueError("bad update direction")
        for j in (0, 3, 6):
            rows[i, CUES.index(line[j+2])] = int(line[j:j+2])
    return unit(rows)


def standard(x):
    x = np.asarray(x, float)
    return (x-x.mean(0))/(x.std(0)+1e-6)


def responses(cost, cap=CAP):
    """One row per available action, one column per paired test before reduction."""
    c = np.asarray(cost)
    if (c.ndim != 2 or not c.size or c.dtype.kind not in "iu" or c.min() < 1
            or c.max() > cap+1):
        raise ValueError("bad cost")
    c = c.astype(np.int32)
    w = c <= cap
    ranks = np.sign(c[None, :, :]-c[:, None, :]).mean(1)
    top = (c == c.min(0)) & w
    return np.stack([w.mean(1), -c.mean(1), ranks.mean(1), top.mean(1),
                     (w/w.sum(0).clip(min=1)).mean(1)], axis=1)


def bank(groups):
    """Fit five equal-school covariance and five ridge directions."""
    xs, us = [], []
    for x, cost in groups:
        if len(x) != len(cost):
            raise ValueError("unaligned alternatives")
        scale = np.sqrt(len(x))
        xs.append(standard(x)/scale)
        us.append(standard(responses(cost))/scale)
    features, labels = np.vstack(xs), np.vstack(us)
    raw = features.T @ labels
    adjusted = np.linalg.solve(features.T @ features+.6*np.eye(features.shape[1]), raw)
    return unit(np.concatenate([raw, adjusted], axis=1).T)


def update(teacher, old, data):
    """Teacher weights combine the ten fitted directions. Zero starts give a fresh solver."""
    return unit(old+.55*unit(teacher @ data))


def trials(start, edits):
    return unit(start+.85*np.vstack([edits, -edits]))
