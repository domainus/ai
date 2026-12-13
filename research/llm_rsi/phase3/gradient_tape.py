"""Frozen noisy gradient reports and the identical weighted sum at both levels."""
from dataclasses import dataclass
from math import comb, pi

import numpy as np

from .profile_batch import dot, unit


def transform(x):
    """Unnormalized Walsh transform on the last axis. Bit j toggles sign j."""
    n = x.shape[-1]
    if not n or n & (n-1):
        raise ValueError("expected a power of two")
    out = np.array(x, copy=True, order="C")
    stride = 1
    while stride < n:
        rows = out.reshape(-1, 2, stride)
        left = rows[:, 0].copy()
        rows[:, 0] += rows[:, 1]
        rows[:, 1] = left-rows[:, 1]
        stride *= 2
    return out


def channel(key, bits, votes):
    """One positive vote and independent signed parities. Hidden at both fits."""
    if votes < 3 or votes % 2 != 1 or not votes-1 <= bits <= 16:
        raise ValueError("invalid committee")
    rng = np.random.default_rng(key)
    span = np.array([0])
    votes_at = np.zeros(1 << bits)
    votes_at[0] = 1
    for _ in range(votes-1):
        j = rng.integers(1, len(votes_at))
        while j in span:
            j = rng.integers(1, len(votes_at))
        span = np.concatenate([span, span ^ j])
        votes_at[j] = rng.choice([-1., 1.])
    return np.sign(transform(votes_at))


def bias(votes):
    return comb(votes-1, (votes-1)//2)/2**(votes-1)


def moments(d, n, b, noise_mean, left, right, truth):
    """Population mean and variance. Both tests must be fixed before sampling."""
    if not (n >= 2 and b > 0 and d > 0 and abs(noise_mean) <= 1):
        raise ValueError("invalid law")
    scale = 2*noise_mean**2/pi
    p, q = np.mean(left*truth), np.mean(right*truth)
    a, c, r = np.mean(left**2), np.mean(right**2), np.mean(left*right)
    mu = scale*p*q
    v = d*(a*c+r*r)/2 - mu**2
    cov = scale*(a*q*q+c*p*p+2*p*q*r)/4 - mu**2
    return float(mu), float((2*v+4*(n-2)*cov)/(b*n*(n-1)))


@dataclass(frozen=True)
class Reports:
    flags: np.ndarray
    gradients: np.ndarray

    def direction(self, h):
        return unit((h[self.flags][:, None, :] @ self.gradients)[:, 0])

    def edges(self):
        gram = self.gradients @ self.gradients.transpose(0, 2, 1)
        n = gram.shape[-1]
        gram[:, np.arange(n), np.arange(n)] = 0.
        return Evidence(self.flags, gram)


@dataclass(frozen=True)
class Evidence:
    flags: np.ndarray
    gram: np.ndarray

    def per_report(self, h):
        return (self.gram @ h[self.flags][..., None])[..., 0]

    def objective(self, h):
        return float(np.mean(self.per_report(h)*h[self.flags])/(self.flags.shape[1]-1))

    def update(self, h):
        # Equivalent to summing the fixed ordered-pair examples without storing them.
        v = self.per_report(h)
        coeff = np.bincount(self.flags.ravel(), weights=v.ravel(), minlength=len(h))
        return transform(coeff)/(self.flags.size*(self.flags.shape[1]-1))


def draw(key, truth, b, n, d, noise_mean):
    if not -1 <= noise_mean <= 1 or n < 2 or b < 1 or d < 1:
        raise ValueError("bad reports")
    rng = np.random.default_rng(key)
    direction = unit(rng.normal(size=(b, d)))
    x = rng.normal(size=(b, n, d))
    z = rng.integers(0, len(truth), size=(b, n))
    flip = np.where(rng.random((b, n)) < (1-noise_mean)/2, -1., 1.)
    y = np.where(dot(x, direction[:, None]) >= 0, 1., -1.)*truth[z]*flip
    reports = Reports(z, x*y[..., None])
    reports.flags.flags.writeable = reports.gradients.flags.writeable = False
    return reports, direction
