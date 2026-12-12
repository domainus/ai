"""Second implementation of role selection, list randomness, grades, likelihoods and tickets."""

import numpy as np

from ..permutation.recount import permanent
from ..prepare import require

Y = np.arange(8)
ROWS = [0, 216, 216, 216, 216, 192, 192, 192]


def draw_orders(stream, size):
    return stream.permuted(np.tile(Y.astype(np.uint8), (size, 1)), axis=1)


def preference(guess):
    require(guess.dtype == np.uint8 and np.all(np.sort(guess, 1) == Y), "bad guess")
    return ((guess.argsort(1)[:, None, :]-Y[:, None]) % 8).reshape(-1, 8)


def lead(p, rank):
    return np.where(p == p.max(axis=1, keepdims=True), rank, 8).argmin(1)


def tickets(arm, g, history, guess):
    q = (history if not g or arm in ("separate", "gradient") else permanent(history)).reshape(-1, 8)
    size = 268435456*max(1, g)**2
    total = q.sum(1, keepdims=True)
    require((total > 0).all(), "impossible evidence")
    post = (q*(size-2097152)//total).astype(np.int64)+262144
    rank = preference(guess)
    mode = lead(q, rank)
    post[np.arange(len(q)), mode] += size-post.sum(1)
    require((lead(post, rank) == mode).all(), "mode changed")
    return post


def partition(arm, g, post, guess, stream):
    """Rebuild the number and order of all lists by row without forward layout code."""
    rank = preference(guess)
    inputs = np.arange(len(post))
    first = inputs//8*8
    x = lead(post, rank)
    second = post[first].copy()
    second[inputs, x] = -1
    y = lead(second, rank[first])
    penalty = post+post[first]
    penalty[inputs, x] = penalty[inputs, y] = 1 << 55
    z = lead(-penalty, rank)
    if arm in ("solo", "nominal", "static"):
        x = guess.ravel().astype(int)
        y = x[first]
        z = np.roll(guess, -1, axis=1).ravel()
        if arm == "static":
            z = np.where(z == y, np.roll(guess, -2, axis=1).ravel(), z)

    native = arm in ("gradient", "frozen") and g > 1
    if native or arm in ("wide", "triple", "nominal", "solo"):
        width = 8 if native or arm == "wide" else 3 if arm == "triple" else 1
        sizes = np.full(1440*len(guess)//width, width, np.uint8)
    else:
        if arm == "adaptive":
            total = post[inputs, x]+post[first, y]
            broad = 5*total < 4*268435456*max(1, g-1)**2
        else:
            use = arm == "broad" or (g <= 2 and arm not in ("pair", "rotor", "static"))
            broad = np.full(len(post), use)
        tables = {(216, True): [7]*30+[6], (192, True): [7]*24+[6]*4,
                  (216, False): [2]*108, (192, False): [2]*96}
        sizes = np.concatenate([tables[ROWS[i % 8], bool(flag)] for i, flag in enumerate(broad)
                                if i % 8]).astype(np.uint8)
    start = np.r_[0, np.cumsum(sizes[:-1], dtype=np.int64)]
    slots = np.repeat(inputs, ROWS*len(guess))
    row = slots[start]
    require(np.array_equal(row.repeat(sizes), slots), "cross-row list")
    if arm == "rotor":
        random = draw_orders(stream, len(row))
        a, w, h = (guess[row//8, random[:, j]] for j in range(3))
    else:
        a, w, h = x[row], y[row], z[row]
    return row, sizes, start, a, w, h


def shuffled(arm, g, post, guess, stream, *, mass=False):
    """Recover the ordered actions from the sequence of independent draws."""
    row, sizes, start, x, y, z = partition(arm, g, post, guess, stream)
    result = np.full(1440*len(guess), -1, int)
    law = np.zeros((len(row), 8)) if mass else None
    d = 64*g*g
    for n in (1, 2, 3, 6, 7, 8):
        ix = np.flatnonzero(sizes == n)
        m = len(ix)
        if not m:
            continue
        a, w, h = x[ix], y[ix], z[ix]
        if n == 1:
            chosen = np.where(stream.integers(128*g*g, size=m) >= d-1, h, a)[:, None]
            weights = (d+1, d-1, 0)
        elif n in (2, 3):
            if n == 2:
                omitted = stream.integers(3, size=m)
                chosen = np.column_stack([np.where(omitted == 0, a, h), np.where(omitted == 2, a, w)])
            else:
                chosen = np.stack([h, a, w], axis=1)
            rare = stream.integers(d, size=m) < 1
            chosen = np.where(rare[:, None], h[:, None], chosen)
            weights = (d+2, d-1, d-1)
        else:
            order = guess[row[ix]//8]
            outside = np.take_along_axis(order, np.argsort(order == h[:, None], axis=1, kind="stable"), 1)
            other = stream.permuted(outside[:, :7].copy(), axis=1)
            copies = 1+(n == 8)
            chosen = np.concatenate((np.tile(h[:, None], (1, copies)), other[:, :n-copies]), axis=1)
        result[start[ix, None]+Y[:n]] = stream.permuted(chosen, axis=1)
        if mass:
            if n <= 3:
                for weight, label in zip(weights, (h, a, w), strict=True):
                    law[ix, label] += weight/sum(weights)
            else:
                law[ix] = (n-copies)/(7*n)
                law[ix, h] = copies/n
    require((result >= 0).all(), "unfilled action")
    return row, sizes, start, z, result, law


def grades(arm, g, guess, truth, row, sizes, start, h, actions, stream):
    """Reconstruct the scale from membership in the favorite's equality cell."""
    proposed = actions[:, None] == Y
    order = np.arange(len(row))
    on = np.logical_or.reduceat(proposed, start, axis=0)
    off = np.where(on[order, h, None], Y != h[:, None], on)
    l = off.sum(1)
    actual = truth[row]
    require(((0 <= actual) & (actual < 8)).all(), "grader accessed missing truth")
    if arm == "perfect":
        coin = None
        suggestion = actual
    else:
        bottom = 30*(1+(g-1)*(5 if arm == "fast" else 1))
        total = 2520*bottom
        coin = stream.integers(total, size=len(row), dtype=np.int32)
        # Calculate each interval in label space, sorted inside/outside J,
        # breaking ties in G order. Invert via the rank of its right endpoint.
        pos = guess.argsort(1)[row//8]+8*(~off)
        at = np.argsort(pos, axis=1)
        num = (2520*(l+2)//(l+2*off[order, actual]))[:, None]
        value = num*(1+2*(Y == actual[:, None]))+(total-10*num)*(Y == h[:, None])
        upper = np.cumsum(value[order[:, None], at], axis=1)
        require((upper[:, -1] == total).all() and (value > 0).all()
                and (upper[order, l-1] == 2520*(l+2)).all(), "scale partition")
        suggestion = at[order, (upper > coin[:, None]).argmax(1)]
    scores = actions == suggestion.repeat(sizes)
    cell = np.logical_and.reduceat(proposed == scores[:, None], start, axis=0)
    event = ~cell[order, h]
    hit = np.logical_or.reduceat(scores, start)
    kept = event.copy()
    if arm == "accept":
        kept &= hit
    if arm in ("perfect", "nominal"):
        kept[:] = True
    if arm == "gradient":
        kept[:] = False
    data = {"cell": (cell @ (1 << Y)).astype(np.uint8), "kept": kept, "event": event,
            "hit": hit, "complete": (on.sum(1) >= 7)}
    if coin is not None:
        data["coin"] = coin
    return data, scores, off, cell


def multiply(arm, g, history, row, kept, off, cell):
    """Use the least common multiple of the eight event denominators per list."""
    inside, event = cell[kept], off[kept]
    if arm == "perfect":
        term = inside.astype(int)
    else:
        term = inside.sum(1, keepdims=True)+2*inside
        if arm == "nominal":
            term += (30*g-10)*(inside & ~event).any(1, keepdims=True)
        else:
            denom = event.sum(1, keepdims=True)+2*event
            term *= np.lcm.reduce(denom, axis=1, keepdims=True)//denom
    rows, first = np.unique(row[kept], return_index=True)
    new = history.copy(order="C")
    if len(rows):
        combined = np.multiply.reduceat(term.astype(object), first, axis=0)
        new.reshape(-1, 8)[rows] *= combined
    common = np.gcd.reduce(new, 2, keepdims=True)
    require((common > 0).all(), "inconsistent assignment")
    return new//common
