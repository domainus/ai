"""Recover the most favorable valid token ranks compatible with the two archived probabilities."""

import numpy as np
import torch

from ..prepare import require


def verify(data):
    logits, aliases = data["path_logits"], data["aliases"]
    active = np.arange(10) < np.repeat([6, 8, 10], 21)[:, None]
    require(logits.shape == (63, 10, 16) and aliases.shape == (63, 10, 2)
            and np.isfinite(logits).all(), "path logits")
    weight = np.exp(logits-logits.max(-1, keepdims=True))
    p = weight/weight.sum(-1, keepdims=True)
    # Do not infer a unique identity from rounded masses. Consider every matching pair.
    candidates = np.ones((*active.shape, 8), bool)
    for j in (0, 1):
        candidates &= np.isclose(p[..., j*8:(j+1)*8], aliases[..., j, None], rtol=1e-12, atol=0)
    require(candidates.any(-1)[active].all(), "impossible alias pair")
    hi = np.maximum(logits[..., :8], logits[..., 8:])
    lo = np.minimum(logits[..., :8], logits[..., 8:])
    if (candidates.sum(-1)[active] > 1).any():
        # Reproduce the stored binary64 operation to disambiguate near ties.
        full = torch.from_numpy(logits).double().softmax(-1).numpy()
        equal = (full[..., :8] == aliases[..., 0, None]) & (full[..., 8:] == aliases[..., 1, None])
        candidates = np.where(equal.any(-1, keepdims=True), equal, candidates)
    # Include both good spellings in the initial counts, then subtract the
    # stronger spelling only if it exceeds the weaker one by more than the margin.
    high = (logits[..., None, :] > hi[..., None]+1e-5).sum(-1)
    low = (logits[..., None, :] > lo[..., None]+1e-5).sum(-1)-(hi > lo+1e-5)
    caps = np.maximum(1/(1+high), 2/(2+low))
    best = np.where(candidates, caps, 0).max(-1)
    limit = np.prod(np.where(active, best, 1.), axis=1)
    require(np.array_equal(limit, data["upper"]), "rank bound disagrees with stored logits")
    return int((candidates.sum(-1)[active] > 1).sum())
