"""Project the signed evidence law and fit the Transformer residual on the same inputs."""

from math import log

import numpy as np
import torch

from ..aliases.model import Model as AliasModel, aggregate
from ..exploration.task import teacher_input
from .design import BATCH, prior
from .lottery import LIMIT, weights

# Positive storage keeps the inherited integer-buffer screen valid. The common offset cancels.
ZERO = LIMIT+1
ETA = log(65/64)


class Model(AliasModel):
    def __init__(self):
        super().__init__()
        self.register_buffer("first", torch.zeros(64, 8, dtype=torch.long))

    def forward(self, tokens):
        y = super().forward(tokens)
        if self.calibrated:
            ids = tokens[:, 0]
            active = ids >= 24
            index = ids[active]
            w = self.surface[index]
            logp = (self.first[index]-ZERO).double()*ETA
            y[active, 0, :16] = torch.cat((logp+torch.log1p(-w), logp+w.log()), -1)
        return y


def new_model(seed):
    torch.manual_seed(seed)
    return Model()


def restore(path):
    model = new_model(0)
    with np.load(path, allow_pickle=False) as data:
        state = {k: torch.from_numpy(data[k]) for k in data}
    for k, v in model.state_dict().items():
        if not state[k].isfinite().all() or state[k].dtype != v.dtype:
            raise ValueError("invalid checkpoint tensor")
    model.load_state_dict(state, strict=True)
    model.calibrated = bool(model.surface.any())
    if model.calibrated:
        if not ((model.surface[24:] > 0) & (model.surface[24:] < 1)).all():
            raise ValueError("invalid projection")
        scores = model.first[24:].numpy()
        if scores.min() < 1 or scores.max() > ZERO+LIMIT or np.ptp(scores, axis=1).max() > LIMIT:
            raise ValueError("invalid evidence range")
    elif model.first.any() or model.offset.any():
        raise ValueError("changed control")
    if model.surface[:24].any() or model.offset[:24].any() or model.first[:24].any():
        raise ValueError("unexpected additive bias")
    return model.eval()


@torch.no_grad()
def calibrate(net, meter, arm, g, winners, updated, old, initial_w):
    ops, _, starts, actions = winners
    x = teacher_input(ops, starts, actions)
    ids, reps, batch = np.unique(x[:, 0].numpy(), return_index=True, return_counts=True)
    if not np.array_equal(ids, np.arange(24, 64)) or not np.array_equal(batch, BATCH):
        raise ValueError("public exposure")
    if np.any(np.abs(updated-prior(arm)).sum(-1) > 64*g*batch):
        raise ValueError("unexpected score magnitude")
    surface = initial_w[reps].copy() if g == 1 else net.surface[ids].numpy().copy()
    target = np.empty((40, 8), float)
    for i, row in enumerate(updated):
        w = weights(row)
        total = sum(w)
        target[i] = [v/total for v in w]
    net.offset.zero_()
    raw = meter.call(net.body, x[reps])[:, 0].double()
    bias = np.log(target)-aggregate(raw).numpy()
    net.offset[ids] = torch.from_numpy((bias-bias.mean(-1, keepdims=True)).astype(np.float32))
    net.surface[ids] = torch.from_numpy(surface)
    net.first[ids] = torch.from_numpy(updated+ZERO)
    net.calibrated = True
    return dict(ids=ids, calibration_inputs=x[reps].numpy(), batch=batch, body_prior=old[reps],
                target=target, fitted=net.offset[ids].numpy(), unbiased_logits=raw.numpy(), surface=surface)
