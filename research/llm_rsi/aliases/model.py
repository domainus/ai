"""A Transformer with one semantic offset and a conditional alias law per input row."""

import numpy as np
import torch

from research.polar_opt.harness_tier2_lm import Transformer
from ..exploration.task import teacher_input
from ..policy import SHAPE
from .design import LAMBDA, beta


def aggregate(logits):
    return torch.logaddexp(logits[..., :8], logits[..., 8:16])


class Model(Transformer):
    def __init__(self):
        super().__init__(SHAPE)
        self.register_buffer("offset", torch.zeros(64, 8))
        self.register_buffer("surface", torch.zeros(64, 8, dtype=torch.float64))
        self.calibrated = False

    def body(self, tokens):
        y = super().forward(tokens)
        shift = self.offset[tokens]
        return torch.cat((y[..., :8]+shift, y[..., 8:16]+shift, y[..., 16:]), -1)

    def forward(self, tokens):
        y = self.body(tokens)
        if not self.calibrated:
            return y
        z = aggregate(y.double())
        w = self.surface[tokens]
        # Inactive rows retain the body's original conditional distribution.
        active = tokens[..., None] >= 24
        w = torch.where(active, w, .5)
        pair = torch.cat((z+torch.log1p(-w), z+w.log()), -1)
        return torch.cat((torch.where(active, pair, y[..., :16]), y[..., 16:]), -1)


def new_model(seed):
    torch.manual_seed(seed)
    return Model()


def restore(path):
    model = new_model(0)
    with np.load(path, allow_pickle=False) as data:
        state = {k: torch.from_numpy(data[k]) for k in data}
    for k, v in state.items():
        if not v.isfinite().all() or v.dtype != (torch.float64 if k == "surface" else torch.float32):
            raise ValueError("invalid checkpoint tensor")
    model.load_state_dict(state, strict=True)
    model.calibrated = bool(model.surface.any())
    if model.calibrated and not ((model.surface[24:] > 0) & (model.surface[24:] < 1)).all():
        raise ValueError("invalid conditional distribution")
    if model.surface[:24].any() or model.offset[:24].any():
        raise ValueError("unexpected additive bias")
    return model.eval()


@torch.no_grad()
def calibrate(net, meter, arm, g, winners, admitted, old, initial_w):
    ops, _, starts, actions = winners
    x = teacher_input(ops, starts, actions)
    ids, reps, row, batch = np.unique(x[:, 0].numpy(), return_index=True, return_inverse=True, return_counts=True)
    if not np.array_equal(ids, np.arange(24, 64)) or not np.isin(batch, (22, 23)).all():
        raise ValueError("incomplete public exposure")
    p = old[reps]
    if g == 1:
        w = initial_w[reps]
    else:
        w = net.surface[ids].numpy().copy()
    kept, high = np.zeros((2, 40, 8), np.int64)
    selected = actions[admitted, 0]
    index = row[admitted], selected % 8
    np.add.at(kept, index, 1)
    np.add.at(high, index, selected//8)
    weight = (beta(arm, g)*batch)[:, None]
    den = weight*p+kept
    semantic = den/(weight+kept.sum(-1, keepdims=True))
    # Positive weighted sum avoids subtractive cancellation for a tiny retained alias.
    rate = LAMBDA[arm]
    surface = w if not rate else ((weight*p+(1-rate)*kept)*w+rate*high)/den
    surface = np.where(kept == 0, w, surface)
    if not ((surface > 0) & (surface < 1)).all():
        raise ValueError("alias underflow")
    net.offset.zero_()
    raw = meter.call(net.body, x[reps])[:, 0].double()
    bias = np.log(semantic)-aggregate(raw).numpy()
    net.offset[ids] = torch.from_numpy((bias-bias.mean(-1, keepdims=True)).astype(np.float32))
    net.surface[ids] = torch.from_numpy(surface)
    net.calibrated = True
    return dict(ids=ids, calibration_inputs=x[reps].numpy(), batch=batch, kept=kept, high=high,
                prior=p, prior_w=w, target=semantic, fitted=net.offset[ids].numpy(),
                unbiased_logits=raw.numpy(), surface=surface)
