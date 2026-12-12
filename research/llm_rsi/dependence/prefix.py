"""Exact single-row projection with KL on selected prefixes for a binary verifier."""

from fractions import Fraction as F
from math import prod

from ..law import winner


def weights(p, n, channel, alpha, abstain):
    """Return per-class mass multipliers for target CE and observed prefixes."""
    if not (0 < p < 1 and 0 <= alpha <= 1 and type(n) is int and n >= 1):
        raise ValueError("interior row and positive width required")
    a, f = channel.a, channel.f
    if channel.c or channel.d or not (0 < f < a < 1):
        raise ValueError("informative binary admission required")
    r = 1-p*a-(1-p)*f
    series = sum(r**i for i in range(n))
    def pair(rate, good):
        anchor = (1-alpha)*good/p
        accepted = alpha*rate*series + anchor
        selected = accepted + alpha*(1-rate)*r**(n-1)
        return (accepted if abstain else selected), selected
    return pair(f, 0), pair(a, 1)


def project_prefixes(tokens, n, channel, *, alpha=F(1), beta=F(1, 2), abstain=True):
    """tokens are the old conditional probabilities of taking the unique correct semantic path."""
    if not tokens or not all(0 < t <= 1 for t in tokens) or beta < 0:
        raise ValueError("positive transitions and nonnegative KL required")
    p = prod(tokens)
    (bad, seen_bad), (good, seen_good) = weights(p, n, channel, alpha, abstain)
    def target(x):
        return bad+(good-bad)*x
    def seen(x):
        return seen_bad+(seen_good-seen_bad)*x
    def total(x):
        return target(x)+beta*seen(x)
    continuation = p
    transitions = []
    for t in tokens:
        new = t*(target(continuation/t)+beta*seen(continuation))/total(continuation)
        transitions.append(new)
        continuation /= t
    ideal = p*(good+beta)/total(p)
    actual = prod(transitions)
    slope = total(1)-total(0)
    if slope == 0:
        return {"token": actual, "program": ideal, "steps": transitions}
    fraction = (good-bad)/slope
    if not (0 <= fraction <= 1 and p <= actual <= ideal <= 1):
        raise ArithmeticError("invalid path projection")
    return {"token": actual, "program": ideal, "steps": transitions,
            "fraction": fraction, "ratio": total(1)/total(p)}


def program(p, n, channel, alpha, beta, abstain):
    q, passed = winner(p, n, channel)
    amt = F(1)
    if abstain:
        r = 1-channel.a*p-channel.f*(1-p)
        q -= p*(1-channel.a)*r**(n-1)
        amt = passed
    return (1-alpha+alpha*q+beta*p)/(1-alpha+alpha*amt+beta)
