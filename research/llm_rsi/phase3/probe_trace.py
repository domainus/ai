"""Public failed XOR traces. Compute proof replies independently of the learner."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import fence
from . import xor as x

OPTIONS = x.rule(a=1, b=-1, c=1, d=-1)
LIMIT = 4_194_304


@dataclass
class Traces:
    size: np.ndarray
    path: np.ndarray
    local: np.ndarray

    def __post_init__(self):
        self.start = self.size.cumsum()-self.size
        self.row = np.repeat(np.arange(len(self.size)), self.size)
        self.pos = np.arange(len(self.row))-self.start[self.row]


@dataclass
class Replies:
    first: np.ndarray
    work: np.ndarray
    stats: dict


def prefixes(roots, moves):
    """Packed post-move states on failed trajectories, in trajectory order."""
    length = (moves >= 0).sum(1)
    start = length.cumsum()-length
    states = np.empty((length.sum(), roots.shape[1]), np.uint32)
    current = roots.copy()
    for step, col in enumerate(moves.T):
        active = col >= 0
        if not active.any():
            break
        selected = current[active]
        x.step(selected, col[active])
        current[active] = selected
        states[start[active]+step] = selected
    return states, start, length


def describe(roots, moves):
    n = roots.shape[1]
    states, start, length = prefixes(roots, moves)
    i, j = np.where(moves >= 0)
    parts, counts = fence.fences(np.concatenate([roots, states]))
    side, mask = parts[:, :, 0], parts[:, :, 3]
    valid = np.arange(2*n) < counts[:, None]
    after = len(length)+np.arange(len(j))
    before = np.where(j == 0, i, after-1)
    dead = (valid & (mask == 0)).any(1)
    end = length.copy()
    np.minimum.at(end, i[dead[after]], j[dead[after]])
    if not (end < length).all() or dead[:len(length)].any():
        raise ArithmeticError("missing contradiction")
    last = after[start+end]
    axis, gate = divmod(moves[i, j], 2*n)
    tag = np.uint64(1) << gate.astype(np.uint64)
    same = valid[before] & (side[before] == axis[:, None])
    forced = (same & (mask[before] == tag[:, None])).any(1)
    take = ~forced & (j <= end[i])
    size = np.bincount(i[take], minlength=len(length))
    if not size.all():
        raise ArithmeticError("all moves certified safe")
    rows, step, pre, post = i[take], j[take], before[take], after[take]
    pos = np.arange(len(rows))-np.repeat(size.cumsum()-size, size)
    rem = size[rows]-pos-1
    until = end[rows]-step
    action = moves[rows, step]
    _, signs, f = x.inspect(np.concatenate([roots, states])[pre], True)
    options = (signs == 1).sum(1)
    local = f[np.arange(len(rows)), action]-f.sum(1)/options[:, None]
    widths = np.bitwise_count(mask).astype(int)
    member = same[take] & ((mask[pre] & tag[take, None]) > 0)
    group = np.sum(member*widths[pre], 1)
    smallest = np.where(valid, widths, 2*n).min(1)
    singles = (widths == 1).sum(1)
    # The last empty group and every cue below are visible before asking for proofs.
    fault = parts[last]
    empty = valid[last] & (mask[last] == 0)
    read = np.bitwise_or.reduce(np.where(empty[:, :, None], fault[:, :, 4:], np.uint64(0)), axis=1)
    touch = (read[rows, axis[take]] & tag[take]) != 0
    boundary = gate[take]//2 + gate[take]%2 - 1
    delta = np.maximum(fault[rows, :, 1].astype(int)-boundary[:, None],
                       boundary[:, None]-fault[rows, :, 2].astype(int))
    nearby = empty[rows] & (axis[take, None] == fault[rows, :, 0])
    distance = np.where(nearby, delta, 3).min(1).clip(0, 3)
    path = np.column_stack([
        size[rows], pos/size[rows], np.log1p(pos), np.log1p(rem), np.log1p(until),
        until == 0, rem == 1, rem == 2, pos == 0, touch, distance == 0, distance,
        group > 0, group == 2, group, smallest[pre], smallest[post],
        singles[pre], singles[post], options, touch/(1+rem)])
    return Traces(size, path, local), states[take], step


def prepare(key, n, t, b):
    clock = perf_counter()
    a = x.tight(key, n, t, b)
    rng = np.random.default_rng(x.seed(key, "queue", n, t))
    length, moves = x.solve(a, rng.bit_generator.random_raw(b), 8*OPTIONS, t)
    bad = length < 0
    if not bad.any():
        raise ValueError("no failures")
    trace, state, step = describe(a[bad], moves[bad])
    keys = rng.bit_generator.random_raw(len(step))
    table_time = perf_counter()

    def prove(rows):
        r = fence.prove(state[rows], int(t-step[rows[0]]-1), LIMIT,
                        keys=keys[rows], w=8*OPTIONS, cache=4096)
        return rows, r.status, r.visits

    status = np.zeros(len(step), np.int8)
    work = np.zeros(len(step), int)
    jobs = [np.where(step == k)[0] for k in np.unique(step)]
    with ThreadPoolExecutor(9) as pool:
        for ix, code, cost in pool.map(prove, jobs):
            status[ix], work[ix] = code, cost
    if not status.all():
        raise ArithmeticError(f"{(status == 0).sum()} proof timeouts")
    first = np.add.reduceat(status == 1, trace.start)
    if not (first < trace.size).all() or not ((status == 1) == (trace.pos < first[trace.row])).all():
        raise ArithmeticError("inconsistent truth")
    digest = sha256()
    for array in (a, moves, trace.size, status, work):
        digest.update(array.tobytes())
    stats = dict(key=key, n=n, t=t, attempts=b, failures=len(first), choices=len(step),
                 answers_sha256=digest.hexdigest(), setup=table_time-clock,
                 full_proof_seconds=perf_counter()-table_time, full_nodes=int(work.sum()),
                 max_nodes=int(work.max()), max_size=int(trace.size.max()))
    return trace, Replies(first, work, stats)
