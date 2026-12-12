"""Public episodes, noisy verifier simulation and score-only selection."""

import numpy as np

from .policy import HORIZON, active


def prompts(stream, count, length=None):
    if length is not None and length not in (3, 4, 5):
        raise ValueError("public lengths must be 3 through 5")
    lengths = (stream.integers(3, 6, size=count, dtype=np.uint8) if length is None
               else np.full(count, length, np.uint8))
    ops = stream.integers(0, 8, size=(count, HORIZON), dtype=np.uint8)
    ops[~active(lengths)] = 0
    return ops, lengths


def labels(ops, lengths, stream):
    if np.any((lengths < 3) | (lengths > 5)):
        raise ValueError("public labels unavailable")
    target = np.empty_like(ops)
    x = np.zeros(len(ops), dtype=np.uint8)
    for i, op in enumerate(ops.T):
        x = ((1 + 2 * (op % 4)) * x + op) % 8
        target[:, i] = x
    return target + 8 * stream.integers(0, 2, size=ops.shape, dtype=np.uint8)


def check_transitions(ops, lengths, tokens):
    """Check the program's own adjacent states, without correct targets or oracle calls."""
    state = tokens % 8
    prev = np.zeros_like(state)
    prev[..., 1:] = state[..., :-1]
    op = ops[:, None, :]
    residual = (state.astype(np.int16) - prev - op * (2 * prev + 1)) % 8
    return ((residual == 0) | ~active(lengths)[:, None]).all(-1)


def grades(valid, noise, channel):
    v = channel.floating()
    high = np.where(valid, v.c, v.d)
    accepted = np.where(valid, v.a, v.f)
    return (noise < accepted).astype(np.uint8) + (noise < high).astype(np.uint8)


def choose(scores, *, cap):
    return (scores > 0 if cap else scores).argmax(axis=-1)
