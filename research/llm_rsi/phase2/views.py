"""Neural verification of whole expressions, with semantics-preserving relabeling."""

import numpy as np
import torch

from .model import Shape, judge_logits
from .runtime import amp, tensor
from .syntax import SLOTS, STEPS, check_programs

JUDGES = (Shape(2, outputs=4), Shape(3, outputs=4), Shape(3, outputs=4))


def shift(tasks, programs, amount):
    """Move card i to i+amount mod arity and translate every reference."""
    check_programs(tasks, programs)
    n = (tasks[:, 1:] > 0).sum(1, keepdims=True)
    if (programs.shape != (len(tasks), STEPS) or amount.shape != (len(tasks),)
            or amount.dtype.kind not in "iu" or (amount < 0).any()
            or (amount >= n[:, 0]).any()):
        raise ValueError("slot rotation")
    offset = amount.astype(np.int64)[:, None]
    slots = np.arange(SLOTS)
    used = slots < n
    index = np.where(used, (slots-offset) % n, slots)
    view = tasks.copy()
    view[:, 1:] = np.take_along_axis(tasks[:, 1:], index, axis=1)
    refs = np.where(programs < SLOTS, (programs+offset) % n, programs)
    return view, refs.astype(programs.dtype)


def rotations(stream, tasks):
    """Three distinct presentations. The first judge always sees the original order."""
    n = (tasks[:, 1:] > 0).sum(1)
    first = stream.integers(1, n)
    second = stream.integers(1, n-1)
    second += second >= first
    return np.stack((np.zeros_like(first), first, second), axis=1).astype(np.int8)


@torch.no_grad()
def opinions(judges, tasks, programs, views, device, size=1024):
    if len(judges) != views.shape[1] or views.shape != (len(tasks), len(JUDGES)):
        raise ValueError("panel layout")
    scores = []
    with amp(device):
        for j, net in enumerate(judges):
            net.eval()
            x, y = shift(tasks, programs, views[:, j])
            parts = []
            for i in range(0, len(x), size):
                sl = slice(i, i+size)
                logits = judge_logits(net, tensor(x[sl], device), tensor(y[sl], device))
                parts.append(logits.cpu().numpy())
            scores.append(np.concatenate(parts))
    raw = np.stack(scores, 1)
    if not np.isfinite(raw).all():
        raise ArithmeticError("invalid judge logits")
    return raw


def probabilities(logits):
    z = logits.astype(np.float64)
    w = np.exp(z-z.max(-1, keepdims=True))
    return w[..., 0]/w.sum(-1)
