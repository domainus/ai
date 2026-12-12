"""A calibrated logit offset on a real causal Transformer. No rule table at inference."""

import numpy as np
import torch

from research.polar_opt.harness_tier2_lm import Transformer
from ..policy import SHAPE
from ..exploration.task import teacher_input
from .design import prior_weight


class Model(Transformer):
    def __init__(self):
        super().__init__(SHAPE)
        # A learned sufficient statistic, fitted outside AdamW and saved in the checkpoint.
        self.register_buffer("offset", torch.zeros(64, 16))

    def forward(self, tokens):
        logits = super().forward(tokens)
        return torch.cat((logits[..., :16]+self.offset[tokens], logits[..., 16:]), dim=-1)


def new_model(seed):
    torch.manual_seed(seed)
    return Model()


def restore(path):
    model = new_model(0)
    with np.load(path, allow_pickle=False) as data:
        state = {k: torch.from_numpy(data[k]) for k in data}
    if any(x.dtype != torch.float32 or not x.isfinite().all() for x in state.values()):
        raise ValueError("invalid tensor")
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.no_grad()
def calibrate(net, meter, arm, g, winners, admitted, old):
    """Each old row receives B*beta pseudo-counts. Only observed accepted aliases add counts."""
    ops, _, starts, actions = winners
    x = teacher_input(ops, starts, actions)
    ids, reps, group, batch = np.unique(x[:, 0].numpy(), return_index=True, return_inverse=True, return_counts=True)
    if not np.array_equal(ids, np.arange(24, 24+8*g)):
        raise ValueError("incomplete public exposure")
    histogram = np.zeros((len(ids), 16), float)
    np.add.at(histogram, (group[admitted], actions[admitted, 0]), 1.)
    if arm != "raw":
        histogram = (histogram+np.roll(histogram, 8, axis=1))/2
    pseudo = (prior_weight(arm, ids, g)*batch)[:, None]
    prior = old[reps]
    target = (pseudo*prior+histogram)/(pseudo+histogram.sum(-1, keepdims=True))
    net.offset.zero_()
    logits = meter.call(net, x[reps])[:, 0].double().numpy()
    bias = np.log(target)-logits
    # Additive constants have no effect. Centering makes offset spectra interpretable.
    net.offset[ids] = torch.from_numpy((bias-bias.mean(-1, keepdims=True)).astype(np.float32))
    return dict(ids=ids, calibration_inputs=x[reps].numpy(), batch=batch, hist=histogram,
                prior=prior, target=target, unbiased_logits=logits, fitted=net.offset[ids].numpy())
