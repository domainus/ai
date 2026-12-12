"""An integer first-position distribution with contextual alias-preserving logit offsets."""

import numpy as np
import torch

from ..aliases.model import Model as AliasModel, aggregate
from ..exploration.task import teacher_input
from .design import allocation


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
            logp = self.first[index].double().log()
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
        if not ((model.surface[24:] > 0) & (model.surface[24:] < 1)).all() or (model.first[24:] <= 0).any():
            raise ValueError("invalid projection")
    elif model.first.any() or model.offset.any():
        raise ValueError("changed control")
    if model.surface[:24].any() or model.offset[:24].any() or model.first[:24].any():
        raise ValueError("unexpected additive bias")
    return model.eval()


@torch.no_grad()
def calibrate(net, meter, seed, arm, g, winners, admitted, old, initial_w):
    ops, _, starts, actions = winners
    x = teacher_input(ops, starts, actions)
    ids, reps, row, batch = np.unique(x[:, 0].numpy(), return_index=True, return_inverse=True, return_counts=True)
    count, num, den = allocation(seed, arm, g)
    if not np.array_equal(ids, np.arange(24, 64)) or not np.array_equal(batch, count):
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
    base = g*count*den
    # Guard the denominator times twenty before either integer update or thresholding.
    if np.any(total > (2**63-1)//(20*(base+num*count))):
        raise OverflowError("projection denominator")
    updated = base[:, None]*first+(num*total)[:, None]*kept
    target = updated/updated.sum(axis=-1, keepdims=True)
    net.offset.zero_()
    raw = meter.call(net.body, x[reps])[:, 0].double()
    bias = np.log(target)-aggregate(raw).numpy()
    net.offset[ids] = torch.from_numpy((bias-bias.mean(-1, keepdims=True)).astype(np.float32))
    net.surface[ids] = torch.from_numpy(surface)
    net.first[ids] = torch.from_numpy(updated)
    net.calibrated = True
    return dict(ids=ids, calibration_inputs=x[reps].numpy(), batch=batch, kept=kept,
                num=num, den=den, first=first, updated=updated, body_prior=old[reps], target=target,
                fitted=net.offset[ids].numpy(), unbiased_logits=raw.numpy(), surface=surface)
