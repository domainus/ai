"""Exact conditional mean over all shuffles of a fixed Best-of-N pool."""

from fractions import Fraction as Q
from math import comb

import numpy as np


def blocks(score, valid):
    """In descending score order, count proposals and errors in each tie."""
    if (valid.dtype != bool or not valid.size or score.shape != valid.shape
            or score.ndim != 1 or score.dtype.kind not in "fiu" or not np.isfinite(score).all()):
        raise ValueError("proposal pool")
    order = np.argsort(score)[::-1]
    values = score[order]
    start = np.r_[0, 1+np.flatnonzero(values[:-1] != values[1:])]
    widths = np.diff(np.r_[start, len(values)])
    wrong = np.add.reduceat((~valid[order]).astype(np.int64), start)
    return tuple(zip(widths.tolist(), wrong.tolist(), strict=True))


def distribute(mass, left, n, t, w):
    """Place one tied block into the still vacant slots, tracking untouched groups."""
    u = len(mass)-1
    out = [0]*(1+min(u, (left-t)//n))
    # choose positions outside i forbidden groups. Differencing forces one more hit.
    diff = [comb(left-i*n, t) for i in range(u+1)]
    for j in range(1+min(w, u)):
        errors = comb(t-j, w-j)
        for i in range(min(len(out), len(diff))):
            if mass[i+j] and diff[i]:
                out[i] += mass[i+j]*comb(i+j, j)*diff[i]*errors
        diff = [a-b for a, b in zip(diff, diff[1:])]
    return out


def all_shuffles(groups, n, k):
    """Expected pass@k of disjoint width-n groups. First maximum wins all ties."""
    groups = tuple(groups)
    if (type(k) is not int or type(n) is not int or min(k, n) < 1
            or any(type(t) is not int or type(w) is not int or t < 1 or not 0 <= w <= t
                   for t, w in groups)):
        raise ValueError("group counts")
    left = sum(t for t, _ in groups)
    if left < n*k:
        raise ValueError("insufficient pool")
    mass, total = [0]*k+[1], 1
    for t, w in groups:
        if len(mass) == 1:
            break
        if t == 1:
            # The proposal can land outside all fresh groups, or hit one if wrong.
            last = min((left-1)//n, len(mass)-1)
            updated = [mass[i]*(left-i*n) for i in range(last+1)]
            if w:
                for i in range(1, len(mass)):
                    updated[i-1] += mass[i]*(i*n)
            mass = updated
            total *= left
        else:
            mass = distribute(mass, left, n, t, w)
            total *= comb(left, t)*comb(t, w)
        left -= t
    if len(mass) != 1 or not 0 <= mass[0] <= total:
        raise ArithmeticError("partition count")
    return Q(total-mass[0], total)


def encode(groups):
    """Canonical bit strings for block endings and errors. No within-tie identities."""
    if not groups:
        raise ValueError("empty pool")
    # Binary block boundaries and the sorted error counts are sufficient statistics.
    ends = "".join("0"*(t-1)+"1" for t, _ in groups)
    wrong = "".join("1"*w+"0"*(t-w) for t, w in groups)
    return tuple(format(int(bits, 2), f"0{(len(bits)+3)//4}x") for bits in (ends, wrong))


def decode(words, size):
    """Require the fixed size and canonical encoding, including all leading zeros."""
    if len(words) != 2 or any(not isinstance(s, str) or len(s) != (size+3)//4 for s in words):
        raise ValueError("encoded word lengths")
    ends, wrong = (format(int(word, 16), f"0{size}b") for word in words)
    pos, groups = 0, []
    for stop, bit in enumerate(ends, 1):
        if bit == "1":
            groups.append((stop-pos, wrong[pos:stop].count("1")))
            pos = stop
    if pos != len(ends) or len(ends) != size or len(wrong) != size or encode(groups) != tuple(words):
        raise ValueError("noncanonical pool")
    return tuple(groups)


def fixed_pool(groups, n, k):
    """All disjoint shuffles, redraw from the same pool, and the finite upper bound."""
    groups = tuple(groups)
    hit = all_shuffles(groups, n, k)
    p = all_shuffles(groups, n, 1) if k > 1 else hit
    size = sum(t for t, _ in groups)//n
    mean = p*size
    low = int(mean)
    delta = mean-low
    misses = (1-delta)*comb(size-low, k)
    if delta:
        misses += delta*comb(size-low-1, k)
    upper = 1-misses/comb(size, k)
    plugin = 1-(1-p)**k
    if not 0 <= plugin <= hit <= upper <= 1:
        raise ArithmeticError("disjoint shuffle bounds")
    return hit, plugin, upper
