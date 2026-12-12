"""Bind packed deployment votes to the registered draws without consulting any oracle."""

import numpy as np

from ..policy import rng
from ..prepare import require


def draws(tag, seed, shape):
    """Rebuild the count law in integer units, then permute vote indices."""
    stream = rng(tag, seed)
    yes = stream.integers(1433600, size=shape)
    no = stream.integers(9536000, size=shape)
    good = np.where(yes < 1168627, 174, np.where(yes < 1168627+5*15399, 188, 189))
    bad = np.where(no < 17827, 174, np.where(no < 17827+149*57827, 24, 25))
    shape195 = (*shape, 195)
    order = stream.permuted(np.broadcast_to(np.arange(195, dtype=np.uint8), shape195), axis=-1)
    top = stream.integers(3150, size=shape195, dtype=np.uint16)
    coin = stream.integers(1 << 32, size=shape, dtype=np.int64)
    tie = stream.integers(125, size=shape, dtype=np.uint8)
    return good, bad, order, top, coin, tie


def bind(data, draw, previous, index=...):
    good, bad, order, lo, coin, tie = draw
    truth = data["valid"][index]
    require(truth.dtype == bool and truth.shape == coin.shape and
            type(previous) is int and 0 <= previous <= 900, "panel context")
    count = np.where(truth, good, bad)
    middle = order < count[..., None]
    top = (lo < np.where(truth, 1050, 1350-previous)[..., None]) & ~middle
    for key, wanted in (("middle", np.packbits(middle, axis=-1)), ("top", np.packbits(top, axis=-1)),
                        ("coin", coin), ("tie", tie)):
        actual = data[key][index]
        require(actual.dtype == wanted.dtype and np.array_equal(actual, wanted), "unbound panel "+key)
    return truth.size


def initial(data, seed, tag, count):
    n, trials, width = data["valid"].shape
    base = draws(tag+"-eval-grades", seed, (n, trials))
    extra = draws(tag+"-search", seed, (n, trials, width-1))
    checked = bind(data, base, count, np.s_[:, :, 0])+bind(data, extra, count, np.s_[:, :, 1:])
    return base, checked
