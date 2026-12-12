"""Public Countdown problems and a vectorized, public-only labeling service."""

import numpy as np

from .syntax import ADD, DIV, MUL, PAD, SLOTS, STEPS, SUB

SMALL = np.arange(1, 11, dtype=np.int16)
LARGE = np.array([12, 15, 20, 25, 50, 75, 100], dtype=np.int16)
CARDS = np.concatenate((SMALL, LARGE))
EXACT, BELOW, ABOVE, ILLEGAL = range(4)


def check(tasks):
    if tasks.ndim != 2 or tasks.shape[1] != 1+SLOTS or tasks.dtype.kind not in "iu":
        raise ValueError("task layout")
    target, cards = tasks[:, 0], tasks[:, 1:]
    live = cards > 0
    if (not np.isin(cards, [0, *CARDS.tolist()]).all() or not np.all((10 <= target) & (target <= 999))
            or (live.sum(1) < 3).any() or (live[:, 1:] & ~live[:, :-1]).any()
            or (target[:, None] == cards).any()):
        raise ValueError("invalid public task")
    ordered = np.sort(cards, axis=1)
    if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] != 0)).any():
        raise ValueError("repeated card")
    if ((cards > 10).sum(1) > 1).any():
        raise ValueError("outside public support")


def key(tasks):
    """Input order cannot move the same multiset and target between splits."""
    check(tasks)
    mask = np.zeros(len(tasks), np.int64)
    for j, c in enumerate(CARDS):
        mask |= (tasks[:, 1:] == c).any(1).astype(np.int64) << j
    return mask*1024 + tasks[:, 0].astype(np.int64)


def bucket(tasks):
    # A fixed deterministic integer mixer, independent of generation order.
    x = key(tasks)
    x = ((x ^ (x >> 16))*0x45d9f3b) & 0xffffffff
    x = ((x ^ (x >> 16))*0x45d9f3b) & 0xffffffff
    return (x ^ (x >> 16)) % 100


def development(tasks):
    return bucket(tasks) % 10 == 0


ROLES = {"foundation": (0, 4), "judge": (4, 8), "anchor": (8, 9), "query": (9, 10)}


def partition(tasks, role):
    """Split by target and unordered cards, stable under every permutation."""
    if role not in ROLES:
        raise ValueError("public training role")
    lo, hi = ROLES[role]
    k = bucket(tasks)
    return (k % 10 != 0) & (k >= 10*lo) & (k < 10*hi)


def grade(tasks, programs):
    """Run each program with an integer stack. Never grade a held-out task."""
    check(tasks)
    size = len(tasks)
    if programs.shape != (size, STEPS) or programs.dtype.kind not in "iu":
        raise ValueError("program layout")
    rows = np.arange(size)
    n = (tasks[:, 1:] > 0).sum(1)
    data = np.zeros((size, SLOTS), np.int64)
    height = np.zeros(size, int)
    used = np.zeros(size, np.int64)
    valid = np.ones(size, bool)
    for t, token in enumerate(programs.T):
        live = t < 2*n-1
        card = (token >= 0) & (token < SLOTS)
        op = (token >= ADD) & (token <= DIV)
        index = token.clip(0, SLOTS-1).astype(int)
        bit = 1 << index
        push = live & card & (index < n) & (used & bit == 0) & (height < SLOTS)
        reduce = live & op & (height >= 2)
        valid &= push | reduce | (~live & (token == PAD))
        used |= np.where(push, bit, 0)
        a = data[rows, np.maximum(height-2, 0)]
        b = data[rows, np.maximum(height-1, 0)]
        # Malformed expressions remain invalid. Only rows with two operands use this value.
        divisor = np.maximum(1, b)
        value = np.select((token == ADD, token == SUB, token == MUL),
                          (a+b, a-b, a*b), default=a//divisor)
        valid &= ~reduce | ((value > 0) & ((token != DIV) | (a % divisor == 0)))
        data[rows[reduce], height[reduce]-2] = np.where(valid & reduce, value, 1)[reduce]
        data[rows[push], height[push]] = tasks[rows[push], index[push]+1]
        height += push.astype(int)-reduce
    valid &= (height == 1) & (used == (1 << n)-1)
    diff = data[:, 0]-tasks[:, 0].astype(np.int64)
    return np.select((~valid, diff < 0, diff > 0), (ILLEGAL, BELOW, ABOVE), EXACT).astype(np.uint8)


def worked(rng, count, n, large):
    """Reduce a random binary tree, then scramble the input slots independently."""
    if n not in range(3, SLOTS+1) or large not in (0, 1):
        raise ValueError("public arity and number of large cards")
    cards = rng.permuted(np.broadcast_to(SMALL, (count, len(SMALL))), axis=1)[:, :n].copy()
    if large:
        cards[:, 0] = rng.choice(LARGE, count)
    rows = np.arange(count)
    values = cards.astype(np.int64)
    expr = np.full((count, n, STEPS), PAD, np.int16)
    expr[:, :, 0] = np.arange(n)
    lengths = np.ones((count, n), int)
    for left in range(n, 1, -1):
        i = rng.integers(left, size=count)
        j = rng.integers(left-1, size=count)
        j += j >= i
        a, b = values[rows, i], values[rows, j]
        op = rng.choice([ADD, SUB, MUL, DIV], count, p=[.29, .27, .29, .15])
        swap = ((op == DIV) | (op == SUB)) & (b > a)
        i, j = np.where(swap, j, i), np.where(swap, i, j)
        a, b = values[rows, i], values[rows, j]
        # If the chosen direction cannot reduce legally, use addition.
        op[(op == SUB) & (a == b) | (op == DIV) & (a % b != 0)] = ADD
        values[rows, i] = np.select((op == ADD, op == SUB, op == MUL),
                                   (a+b, a-b, a*b), default=a//b)
        start, length = lengths[rows, i], lengths[rows, j]
        for pos in range(2*(n-left)+1):
            keep = length > pos
            expr[rows[keep], i[keep], start[keep]+pos] = expr[rows[keep], j[keep], pos]
        expr[rows, i, start+length] = op
        lengths[rows, i] = start+length+1
        # The last live subtree fills the consumed slot, including when it was i.
        for x in (values, lengths, expr):
            x[rows, j] = x[:, left-1]
    target = values[:, 0]
    take = (target >= 10) & (target <= 999) & (cards != target[:, None]).all(1)
    output = np.zeros((count, SLOTS+1), np.int16)
    output[:, 0] = np.where(take, target, 0)
    slots = rng.permuted(np.broadcast_to(np.arange(n), (count, n)), axis=1)
    output[rows[:, None], slots+1] = cards
    program = expr[:, 0]
    r, t = np.where(program < SLOTS)
    program[r, t] = slots[r, program[r, t]]
    return output[take], program[take]


def problems(rng, count, arities=(4, 5, 6), *, dev=False, role=None):
    """Balanced cell counts, randomly interleaved. Sampling is with replacement."""
    if count < 1 or not arities:
        raise ValueError("empty task request")
    if role is not None and (dev or role not in ROLES):
        raise ValueError('public training role')
    factor = (16 if dev else 2) if role is None else (6 if role in ('foundation', 'judge') else 24)
    cells = [(n, large) for n in arities for large in (0, 1)]
    tasks, answers = [], []
    for k, (n, large) in enumerate(cells):
        need = (count+len(cells)-1-k)//len(cells)
        for _ in range(1024):
            if not need:
                break
            size = min(16384, max(128, factor*need))
            x, y = worked(rng, size, n, large)
            take = development(x) == dev if role is None else partition(x, role)
            use = np.flatnonzero(take)[:need]
            tasks.append(x[use])
            answers.append(y[use])
            need -= len(use)
        if need:
            raise RuntimeError('public rejection budget exhausted')
    order = rng.permutation(count)
    return np.concatenate(tasks)[order], np.concatenate(answers)[order]
