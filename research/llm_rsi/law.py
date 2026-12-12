"""One prompt, independent samples, first maximum. Works with rational or array inputs."""

from dataclasses import dataclass
from fractions import Fraction as F


@dataclass(frozen=True)
class Channel:
    """Upper tail and total passing probabilities conditional on validity and error."""

    c: F = F(1, 32)
    a: F = F(15, 16)
    d: F = F(1, 4)
    f: F = F(3, 8)

    def __post_init__(self):
        if not (0 <= self.c <= self.a <= 1 and 0 <= self.d <= self.f <= 1):
            raise ValueError("require 0 <= top <= pass <= 1 for each class")

    def capped(self):
        return Channel(0, self.a, 0, self.f)

    def floating(self):
        return Channel(*map(float, (self.c, self.a, self.d, self.f)))


FIXED = Channel()
PERFECT = Channel(0, 1, 0, 0)
ALPHA = F(10, 13)
BETA = F(1, 2)


def adaptive(previous_validity):
    d = F(3, 8) - previous_validity / 4
    return Channel(d=d, f=d + F(1, 8))


def winner(p, n, channel=FIXED):
    """Validity and acceptance, including the all-rejected fallback. No division by class mass."""
    if type(n) is not int or n < 1:
        raise ValueError("positive integer search width required")
    c, a, d, f = channel.c, channel.a, channel.d, channel.f
    u = 1 - (p * c + (1 - p) * d)
    r = 1 - (p * a + (1 - p) * f)
    # Complete homogeneous sums for a first top score and a first middle score.
    top, middle, rejected = 1, 1, 1
    for _ in range(n - 1):
        rejected = rejected * r
        top, middle = 1 + u * top, u * middle + rejected
    return p * (c * top + (a - c) * middle + (1 - a) * rejected), 1 - r**n


def project(p, q, alpha=ALPHA, beta=BETA, anchor=1):
    """Population optimum of cross-entropy plus beta KL(old || new)."""
    if not (0 <= alpha <= 1 and beta >= 0 and 0 <= anchor <= 1):
        raise ValueError("invalid mixing or regularization")
    return ((1 - alpha) * anchor + alpha * q + beta * p) / (1 + beta)


def step(p, y, *, cap=False):
    """One homogeneous population update. y is the previous selected validity."""
    channel = adaptive(y)
    q, _ = winner(p, 8, channel.capped() if cap else channel)
    return project(p, q), q
