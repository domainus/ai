"""Project the empirical first-action counts and fit the contextual logit residual."""

import numpy as np
import torch

from ..aliases.model import aggregate
from ..cadence.model import new_model, restore
from ..exploration.task import teacher_input
from .design import BATCH


@torch.no_grad()
def calibrate(net, meter, g, winners, admitted, old, initial_w):
    ops, _, starts, actions = winners
    x = teacher_input(ops, starts, actions)
    ids, reps, row, batch = np.unique(x[:, 0].numpy(), return_index=True, return_inverse=True, return_counts=True)
    if not np.array_equal(ids, np.arange(24, 64)) or not np.array_equal(batch, BATCH):
        raise ValueError("public exposure")
    if g == 1:
        first = np.ones((40, 8), np.int64)
        surface = initial_w[reps].copy()
    else:
        first = net.first[ids].numpy().copy()
        surface = net.surface[ids].numpy().copy()
    kept = np.zeros_like(first)
    np.add.at(kept, (row[admitted], actions[admitted, 0] % 8), 1)
    total = first.sum(axis=-1)
    base = g*batch
    # Guard the denominator times eight before either integer update or thresholding.
    if np.any(total > (2**63-1)//(8*(base+batch))):
        raise OverflowError("projection denominator")
    updated = base[:, None]*first+total[:, None]*kept
    target = updated/updated.sum(axis=-1, keepdims=True)
    net.offset.zero_()
    raw = meter.call(net.body, x[reps])[:, 0].double()
    bias = np.log(target)-aggregate(raw).numpy()
    net.offset[ids] = torch.from_numpy((bias-bias.mean(-1, keepdims=True)).astype(np.float32))
    net.surface[ids] = torch.from_numpy(surface)
    net.first[ids] = torch.from_numpy(updated)
    net.calibrated = True
    return dict(ids=ids, calibration_inputs=x[reps].numpy(), batch=batch, kept=kept,
                first=first, updated=updated, body_prior=old[reps], target=target,
                fitted=net.offset[ids].numpy(), unbiased_logits=raw.numpy(), surface=surface)
