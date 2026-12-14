"""39C. Exact span and single-deletion support in the binary word space."""

import numpy as np


def encode(x):
    if x.ndim != 2 or not np.all((x == 0) | (x == 1)):
        raise ValueError("not binary bags")
    rows = np.packbits(x.astype(np.uint8), axis=1, bitorder="little")
    return [int.from_bytes(row,"little") for row in rows]


class Space:
    """Each pivot carries a mask of original rows that produce it."""

    def __init__(self, rows=()):
        self.pivots = {}
        self.supported = 0
        self.size = 0
        for row in rows:
            self.append(row)

    def __len__(self):
        return len(self.pivots)

    def reduce(self, row):
        if type(row) is not int or row < 0:
            raise ValueError("invalid binary word")
        mask = remainder = 0
        while row:
            i = row.bit_length()
            if i in self.pivots:
                pivot, original = self.pivots[i]
                row ^= pivot
                mask ^= original
            else:
                bit = 1 << (i-1)
                remainder |= bit
                row ^= bit
        return remainder,mask

    def append(self, row):
        rem, mask = self.reduce(row)
        mask |= 1 << self.size
        self.size += 1
        if rem:
            self.pivots[rem.bit_length()] = (rem,mask)
        else:
            self.supported |= mask
        return bool(rem)

    def backed(self):
        return np.array([bool((self.supported >> j) & 1) for j in range(self.size)],
                        dtype=bool)

    @property
    def safe_rank(self):
        return len(self) - self.size + self.supported.bit_count()

    def signatures(self, words):
        """Equal first components identify pairs in span. XOR the masks for gain."""
        classes = {}
        result, masks = [], []
        for word in words:
            rem, m = self.reduce(word)
            result.append(classes.setdefault(rem,len(classes)))
            masks.append(m & ~self.supported)
        return np.asarray(result),masks


def increments(masks, passes):
    found = 0
    for m,y in zip(masks,passes,strict=True):
        if y:
            found |= m
    return found.bit_count()


def indices(mask):
    if type(mask) is not int or mask < 0:
        raise ValueError("invalid support mask")
    while mask:
        b = mask & -mask
        yield b.bit_length()-1
        mask ^= b


def choose(masks, probabilities, budget):
    """Greedy expected rank under independent forecast approvals."""
    p = np.asarray(probabilities, float)
    if (p.shape != (len(masks),) or not 0 <= budget <= len(masks)
            or not np.all((p>=0)&(p<=1))):
        raise ValueError("invalid candidate offers")
    n = max((m.bit_length() for m in masks), default=0)
    if not n or not budget:
        return [],0.
    ix = [[*indices(m)] for m in masks]
    rows = np.repeat(np.arange(len(masks)), list(map(len,ix)))
    cols = np.fromiter((j for hit in ix for j in hit), np.int64)
    unseen = np.ones(n)
    unused = p.copy()
    selected = []
    for _ in range(budget):
        values = unused * np.bincount(rows,weights=unseen[cols],minlength=len(p))
        k = int(values.argmax())
        if values[k] <= 0:
            break
        selected.append(k)
        unseen[ix[k]] *= 1.-p[k]
        unused[k] = 0.
    return selected,float((1.-unseen).sum())
