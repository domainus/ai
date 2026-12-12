"""Exact rational coupling of eight categorical draws. The grader's coins are separate."""

import numpy as np

Q = 8
LCM = 420  # 1 through 7
LIMIT = (1 << 28)*36
LABELS = np.arange(Q)


def layout(tickets):
    if tickets.dtype != np.int64 or tickets.ndim != 2 or tickets.shape[1] != Q:
        raise ValueError("expected rows of eight integer masses")
    if not tickets.size or tickets.min() < 0 or tickets.max() > LIMIT:
        raise ValueError("proposal ticket bounds")
    totals = tickets.sum(-1)
    size = int(totals[0])
    if not 0 < size <= LIMIT or size % Q or not (totals == size).all():
        raise ValueError("expected a common denominator divisible by eight")
    return size


def allocation(tickets, size):
    """Use units of 1/(420*size). Each tight-cut candidate is integral in these units."""
    unit = LCM*size
    capacity = tickets*(LCM*Q)
    small = np.sort(capacity, axis=1).cumsum(1)[:, 1:]
    freq = np.minimum(unit, (small//np.arange(1, Q)).min(1))
    caps = np.minimum(freq[:, None], capacity)
    core = np.minimum(caps, np.maximum(0, 7*freq[:, None]-(caps.cumsum(1)-caps)))
    if not np.array_equal(core.sum(1), 7*freq):
        raise ArithmeticError("incomplete core allocation")
    return freq, freq[:, None]-core, capacity-core


def locate(draws, masses):
    """Inversion with zero-width intervals skipped. Rows are independent lists."""
    y = np.zeros(draws.shape, np.uint8)
    for cut in masses.cumsum(1)[:, :-1].T:
        y += draws >= cut[:, None]
    return y


def sample(route, tickets, stream, *, permute=True):
    # Forecast-only set statistics may skip the permutation. Slot marginals then differ.
    size = layout(tickets)
    n = len(tickets)
    digits = np.zeros((n, 9), np.int64)
    if route == "spread":
        order = np.argsort(-tickets, axis=1, kind="stable")
        step = size//Q
        digits[:, 0] = stream.integers(step, size=n)
        rank = locate(digits[:, :1]+step*LABELS, np.take_along_axis(tickets, order, axis=1))
        state = np.take_along_axis(order, rank, axis=1).astype(np.uint8)
    elif route == "reveal":
        freq, omission, fill = allocation(tickets, size)
        digits[:, 0] = stream.integers(LCM*size, size=n)
        digits[:, 1:] = stream.integers((Q*LCM*size-7*freq)[:, None], size=(n, Q))
        state = locate(digits[:, 1:], fill)
        core = digits[:, 0] < freq
        omit = locate(digits[core, :1], omission[core])
        state[core, :7] = LABELS[:7]+(LABELS[:7] >= omit)
    elif route in ("iid", "same"):
        count = Q if route == "iid" else 1
        draw = digits[:, :count]
        draw[:] = stream.integers(size, size=draw.shape)
        state = np.broadcast_to(locate(draw, tickets), (n, Q))
    else:
        raise ValueError("unknown coupling")
    slots = np.broadcast_to(LABELS.astype(np.uint8), (n, Q))
    if permute and route in ("reveal", "spread"):
        slots = stream.permuted(slots, axis=1)
    return np.take_along_axis(state, slots, axis=1), dict(digits=digits, slots=slots)
