"""Public practice and exact-cover transfer with a fresh reporting convention per source."""
from dataclasses import dataclass
from math import comb, pi, sqrt

import numpy as np

from .domain import seed
from .profile_batch import unit

D, SOURCES, PROBES = 12, 48, 5
PRACTICE, ADVICE = .90, .90
DEPTHS = (4, 6, 8)


def signs(rng, mean, size):
    return np.where(rng.random(size) < (1+mean)/2, 1, -1)


@dataclass(frozen=True)
class Study:
    conventions: np.ndarray
    replies: np.ndarray
    lessons: np.ndarray
    u: np.ndarray


def school(key, count, sources=SOURCES, probes=PROBES):
    rng = np.random.default_rng(key)
    u = unit(rng.normal(size=(count, D)))
    s = signs(rng, 0., (count, sources))
    votes = signs(rng, ADVICE, s.shape)
    x = rng.normal(size=(count, sources, D))
    asked = np.sign((x*u[:, None, :]).sum(-1))
    y = s*votes*asked
    check = signs(rng, PRACTICE, (count, sources, probes))
    return Study(s, s[..., None]*check, x*y[..., None], u)


def diagnose(unwrapped):
    if unwrapped.shape[-1] % 2 != 1 or not np.isin(unwrapped, [-1, 1]).all():
        raise ValueError("require an odd number of signs")
    return np.sign(unwrapped.sum(-1))


def train(lessons, estimate):
    if lessons.shape[:-1] != estimate.shape:
        raise ValueError("unmatched source")
    return (lessons*estimate[..., None]).mean(-2)


def theory(agreement, depth, n=SOURCES, m=PROBES):
    """Per-position signed agreement, arbitrary independent bipolar errors."""
    if not -1 <= agreement <= 1 or min(n, m, depth) < 1 or m % 2 == 0:
        raise ValueError("invalid channel")
    p = (1+PRACTICE*agreement**depth)/2
    reliable = sum(comb(m, k)*p**k*(1-p)**(m-k) for k in range(m//2+1, m+1))
    mu = sqrt(2/pi)*ADVICE*(2*reliable-1)
    return dict(vote=p, correct=reliable, mean=mu, variance=(1-mu**2)/n, orthogonal=(D-1)/n)


def statistics(data, estimate):
    raw = train(data.lessons, estimate)
    projection = (raw*data.u).sum(-1)
    return dict(correct=float((estimate == data.conventions).mean()),
                mean=float(projection.mean()), variance=float(projection.var()),
                orthogonal=float((np.square(raw).sum(-1)-projection**2).mean()),
                alignment=float((unit(raw)*data.u).sum(-1).mean()))
