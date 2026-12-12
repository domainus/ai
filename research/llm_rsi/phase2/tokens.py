"""Trace checks and per-prompt distribution measurements, evaluated on fixed prefixes."""

import numpy as np

from .syntax import ACTIONS, PAD, SLOTS, STEPS, check_programs


def distribution(raw, mask):
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite logit")
    x = np.where(mask, raw.astype(np.float64), -np.inf)
    z = x-x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    norm = e.sum(axis=-1, keepdims=True)
    return e/norm, np.where(mask, z-np.log(norm), 0.)


def verify(tasks, programs, raw, *, digits=None, lp=None, prior=None):
    """Rebuild legal actions and rederive the recorded choices without a model."""
    h, draws = programs.shape[:2]
    if (len(tasks) != h or programs.shape != (h, draws, STEPS)
            or programs.dtype != np.uint8 or raw.shape != (h, draws, STEPS, ACTIONS)
            or raw.dtype != np.float32 or ((lp is None) != (digits is None))):
        raise ValueError("trace layout")
    if digits is not None:
        if (digits.shape != programs.shape or lp.shape != programs.shape
                or digits.dtype != np.float64 or lp.dtype != np.float64
                or not ((digits >= 0) & (digits < 1)).all()):
            raise ValueError("uniform layout")
    if prior is not None and (prior.shape != raw.shape or prior.dtype != raw.dtype):
        raise ValueError("counterfactual trace")
    check_programs(np.repeat(tasks, draws, axis=0), programs.reshape(-1, STEPS))
    n = np.count_nonzero(tasks[:, 1:], axis=1)[:, None]
    free = np.broadcast_to(np.arange(SLOTS) < n[:, :, None], (h, draws, SLOTS)).copy()
    depth = np.zeros((h, draws), np.int16)
    entropy = np.zeros((h, draws))
    kl, likelihood, reference = (np.zeros_like(entropy) for _ in range(3))
    maxerr = 0.
    for i in range(STEPS):
        op = programs[:, :, i]
        live = i < 2*n-1
        binary = np.repeat((depth >= 2)[:, :, None], 4, axis=2)
        mask = np.concatenate((free, binary), axis=2)
        mask[:, :, 0] |= ~live
        score = raw[:, :, i]
        weights, log = distribution(score, mask)
        if digits is not None:
            # Reconstruct the inverse CDF using a sequential sum as in sampling.
            value = np.where(mask, score.astype(float), -np.inf)
            cum = np.exp(value-value.max(2, keepdims=True)).cumsum(2)
            pick = (cum/cum[:, :, -1:] <= digits[:, :, i, None]).sum(2)
        else:
            pick = np.argmax(np.where(mask, score, -np.inf), 2)
        if not np.array_equal(np.where(live, pick, PAD), op):
            raise ValueError("recorded action disagrees with logits")
        chosen = np.where(live, np.take_along_axis(log, pick[:, :, None], 2)[:, :, 0], 0.)
        if digits is not None:
            err = float(np.max(np.abs(chosen-lp[:, :, i])))
            if not err < 1e-12:
                raise ValueError("recorded log probability")
            maxerr = max(maxerr, err)
        likelihood += chosen
        entropy -= np.where(live, (weights*log).sum(2), 0.)
        if prior is not None:
            _, comparator = distribution(prior[:, :, i], mask)
            reference += np.where(live, np.take_along_axis(comparator, pick[:, :, None], 2)[:, :, 0], 0.)
            kl += np.where(live, (weights*(log-comparator)).sum(2), 0.)
        free &= op[:, :, None] != np.arange(SLOTS)
        depth += np.where(live, np.where(op < SLOTS, 1, -1), 0)
    if (kl < -1e-10).any():
        raise ArithmeticError("negative KL")
    scale = 2*n[:, 0]-1
    return dict(logp=likelihood, other=reference if prior is not None else None,
                entropy=entropy.mean(1)/scale, kl=kl.mean(1)/scale, maxerr=maxerr)


def mixture(current, base, valid, valid0):
    """Bounded change in valid mass using both proposals. No self-normalization."""
    shape = current["logp"].shape
    if (valid.dtype != bool or valid0.dtype != bool or valid.shape != valid0.shape
            or len(shape) != 2 or valid.shape != shape or base["logp"].shape != shape):
        raise ValueError("incompatible paired bridge")
    if current is base and np.array_equal(valid, valid0):
        return np.zeros(len(valid))
    for side in (current, base):
        if (side["other"] is None or side["other"].shape != shape
                or not np.isfinite(side["other"]).all() or not np.isfinite(side["logp"]).all()):
            raise ValueError("missing or invalid cross-evaluation")
    return (valid*np.tanh((current["logp"]-current["other"])/2)
            +valid0*np.tanh((base["other"]-base["logp"])/2)).mean(1)


def diversity(z, valid):
    if valid.dtype != bool or z.shape[:2] != valid.shape or z.ndim != 3:
        raise ValueError("diversity layout")
    counts = valid.sum(1)
    unique = np.zeros(len(z), int)
    unequal = np.zeros(len(z), int)
    for i, (tokens, mask) in enumerate(zip(z, valid, strict=True)):
        if counts[i]:
            _, freq = np.unique(tokens[mask], axis=0, return_counts=True)
            unique[i] = len(freq)
            unequal[i] = counts[i]**2-freq @ freq
    return dict(solutions=counts, unique=unique, changed_pairs=unequal,
                valid_pairs=counts*(counts-1))
