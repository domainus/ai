"""Find every first action certified by removing one instruction from a tight word."""

import numpy as np

from . import xor as x


def frontier(n, moves):
    """Return the position deleted by each allowed end operation, or -1.

    Inputs are complete reduction paths, already checked at the tight bound.
    Position numbers refer to the executable program, not the reduction path.
    """
    m = np.asarray(moves)
    b, h = m.shape
    if m.dtype.kind not in "iu" or (m < 0).any() or (m >= 4*n).any():
        raise ValueError("complete paths required")
    left = m < 2*n
    i = m//2 % n
    j = i.astype(int) + 2*(m%2).astype(int) - 1
    if (j < 0).any() or (j >= n).any():
        raise ValueError("invalid source")
    pos = np.where(left, h-left.cumsum(1), (~left).cumsum(1)-1)
    row = np.arange(b)
    dest, src = np.empty_like(pos), np.empty_like(pos)
    dest[row[:, None], pos] = np.where(left, i, j)
    src[row[:, None], pos] = np.where(left, j, i)

    deleted = np.full((b, 4*n), -1, np.int32)
    for side in range(2):
        # Suffix S (left) or inverse prefix P^-1 (right). Keep columns
        # of this context and rows of its inverse. Appending a gate to
        # the right needs just one XOR on each array.
        col = np.tile(x.identity(n), (b, 1))
        inv = col.copy()
        for t in (range(h) if side else reversed(range(h))):
            u, v = dest[:, t], src[:, t]
            a, c = col[row, u], inv[row, v]
            ids = np.flatnonzero(((a & (a-1)) | (c & (c-1))) == 0)
            i, j = (np.frexp(z[ids])[1].astype(int)-1 for z in (a, c))
            if side:
                i, j = j, i
            keep = np.abs(i-j) == 1
            action = 2*n*side + 2*i + (j > i)
            out = ids[keep], action[keep]
            if (deleted[out] >= 0).any():
                raise ArithmeticError("repeated deletion on a shortest word")
            deleted[out] = t
            col[row, v] ^= a
            inv[row, u] ^= c
    return deleted
