"""Minimum movement of integer tickets to make all eight-slot lists informative."""

import numpy as np

from ..censored.routing import layout


def apportion(delta, step, reverse=False):
    """Trim a nonnegative vector to a total of step, preserving its order."""
    x = np.maximum(delta, 0)
    # Largest product is < 2**64 at D <= 36*2**28 but may exceed 2**63-1.
    mass = x.sum(1, keepdims=True).astype(np.uint64)
    base, remain = np.divmod(x.astype(np.uint64)*np.uint64(step), mass)
    base, remain = base.astype(np.int64), remain.astype(np.int64)
    if reverse:
        remain = remain[:, ::-1]
    order = np.argsort(-remain, axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    if reverse:
        rank = rank[:, ::-1]
    return base+(rank < step-base.sum(1, keepdims=True))


def cover(tickets):
    """Radial contraction to TV <= 1/8 from uniform, with nearest integer totals."""
    step = layout(tickets)//8
    out = tickets.copy()
    delta = tickets-step
    excess = np.maximum(delta, 0).sum(-1)
    active = excess > step
    x = delta[active]
    out[active] = step+apportion(x, step)-apportion(-x, step, reverse=True)
    if (not (out.sum(1) == 8*step).all() or (out < 0).any()
            or not (np.maximum(step-out, 0).sum(1) <= step).all()
            or not np.array_equal(out.argmax(1), tickets.argmax(1))
            or not np.array_equal(abs(out-tickets).sum(1), 2*np.maximum(excess-step, 0))):
        raise ArithmeticError("infeasible cover")
    return out
