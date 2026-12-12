"""Reconstruct both halves of the neural search check from released integer counts."""

from functools import lru_cache
from math import comb

import numpy as np

WIDTHS = (1, 2, 4, 8, 16, 32, 64)
VOTES = (np.arange(8)[:, None] >> np.arange(3)) & 1


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=np.float64), where=b != 0)


@lru_cache(maxsize=2)
def chance(m):
    """Subset hits via the successive ratio of miss probabilities."""
    out = np.zeros((m+1, len(WIDTHS)))
    for j, n in enumerate(WIDTHS):
        missed = 1
        for c in range(1, m+1):
            missed *= max(m-c+1-n, 0)/(m-c+1)
            out[c, j] = 1-missed
    return out


def realized(m, hist, kept):
    """Return A,Q,W,Pr(any false admission) for a subset of one slate."""
    true = hist[..., 0, :].sum(-1, dtype=np.int64)
    tp, total = kept[..., 0].astype(np.int64), kept.sum(-1, dtype=np.int64)
    fp = total-tp
    hit = chance(m)[total]
    wrong = hit*ratio(fp, total)[..., None]
    valid = hit-wrong+(1-hit)*ratio(true-tp, m-total)[..., None]
    return np.stack([hit, valid, wrong, chance(m)[fp]], axis=-1)


def predict(hist):
    """Without a coin approximation, integrate the registered one-in-three rule."""
    # Last two dimensions are semantic class and vote mask. Pool errors before products.
    classes = np.stack([hist[..., 0, :], hist[..., 1:, :].sum(-2, dtype=np.int64)], axis=-2)
    count = classes.sum(-1)
    singles = classes @ VOTES
    joint = classes @ np.array([comb(i.bit_count(), 2) for i in range(8)])
    pairs = (singles.sum(-1)**2-(singles**2).sum(-1))//2
    # Last axes now model (real intersections or independence), class (right or wrong).
    mass = np.stack([joint, ratio(pairs, count)], axis=-2)/(3*64)
    tp, fp = mass[..., 0, None], mass[..., 1, None]
    base = count[..., 0, None, None]/64
    miss = np.clip(1-tp-fp, 0, 1)
    n = np.array(WIDTHS)
    # E[number inspected] solves L(2N)=(1+miss**N)*L(N).
    reach = np.cumprod(1+miss**n[:-1], axis=-1)
    reach = np.concatenate([np.ones_like(miss), reach], axis=-1)
    return np.stack([reach*(tp+fp), reach*tp+(base-tp)*miss**(n-1), reach*fp], axis=-1)


def check(t, cell):
    """One checkpoint, all seeds and views. No access to raw programs or grades."""
    h, a, h1, a1 = (t[key][:, cell].astype(np.int64)
                    for key in ("atoms", "admitted", "first_atoms", "first_admitted"))
    full = realized(128, h, a)
    held = realized(64, h-h1, a-a1)
    predicted = predict(h1)
    for name, observed in (("guard_curve", full), ("held", held), ("split", predicted)):
        if not np.allclose(observed.mean(2), t[name][:, cell], rtol=0, atol=5e-13):
            raise ValueError(f"count replay {cell}/{name}")
    delta = predicted-held[..., None, :, :3]
    return dict(mae=np.abs(delta).mean((0, 2)), rms=np.sqrt((delta**2).mean((0, 2))))


def errors(atoms):
    """Pooled frequencies. Pearson is undefined at constant binary margins."""
    items = np.asarray(atoms, dtype=np.int64)
    if items.shape != (8,) or (items < 0).any():
        raise ValueError("vote histogram")
    total = int(items.sum())
    counts = items @ VOTES
    rates = [int(i)/total if total else None for i in counts]
    both, corr = [], []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        a, b = int(counts[i]), int(counts[j])
        c = int(items @ (VOTES[:, i]*VOTES[:, j]))
        both.append(c)
        d = a*b*(total-a)*(total-b)
        corr.append((c*total-a*b)/d**.5 if d else None)
    return dict(n=total, errors=counts.tolist(), rates=rates, pairs=both, pearson=corr,
                triple=int(items[7]), independent=float(np.prod(rates)) if total else None)
