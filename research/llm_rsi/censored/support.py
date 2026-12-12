"""Check whether every archived represented set is attainable by its assigned coupling."""

import numpy as np

from ..prepare import require
from .decode import route
from .routing import allocation, layout, LCM

LABELS = np.arange(8)
BITS = 1 << LABELS


def possible(name, grid, masks):
    """All forecast grids have a strictly positive exploration floor."""
    require(grid.shape == (len(masks), 8) and grid.dtype == np.int64 and
            masks.dtype == np.uint8 and masks.ndim == 2 and (grid > 0).all(), "invalid grid")
    size = layout(grid)
    if name == "iid":
        return masks > 0
    if name == "same":
        return np.isin(masks, BITS)
    if name == "spread":
        order = np.argsort(-grid, kind="stable", axis=1)
        mass = np.take_along_axis(grid, order, axis=1)
        step = size//8
        start = (mass.cumsum(1)-mass) % step
        # The set changes only at interval boundaries, including the wrap at zero.
        hits = (start[:, :, None]-start[:, None, :]) % step < mass[:, None, :]
        options = (hits*BITS[order][:, None, :]).sum(2)
        return (masks[:, :, None] == options[:, None, :]).any(2)
    require(name == "reveal", "unknown route")
    freq, omit, fill = allocation(grid, size)
    leftover = ((fill > 0)*BITS).sum(1)
    failed = (masks != 0) & (freq[:, None] < size*LCM) & ((leftover[:, None] & masks) == masks)
    # Omitting i produces all eight labels iff the fill can return i.
    all_eight = (masks == 255) & ((omit > 0) & (fill > 0)).any(1)[:, None]
    can_miss = (omit > 0) & (fill < fill.sum(1, keepdims=True))
    seven = ((masks[:, :, None] == (255-BITS)) & can_miss[:, None]).any(2)
    return failed | all_eight | seven


def validate(folder, names):
    for arm in names:
        for b in (22, 23):
            with np.load(folder/f"{arm}_{b}.npz", allow_pickle=False) as f:
                ids, masks, path = f["ids"], f["masks"], f["timeline"]
            favorite = (ids//8+ids % 8+1) % 8
            initial = (1+7*(favorite[:, None] == LABELS))*((2**28-8*262144)//15)+262144
            # The favorite itself is floored after multiplying by eight. All unused tickets go to it.
            initial[np.arange(len(ids)), favorite] += (1 << 28)-initial.sum(1)
            for g in range(6):
                grid = initial if not g or arm == "static" else path[:, g-1]
                require(possible(route(arm, g+1), grid, masks[:, g]).all(),
                        f"impossible {arm} set at visit {g+1}")
