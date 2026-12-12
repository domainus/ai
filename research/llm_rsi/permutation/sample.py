"""Two-stage causal sampler. Semantic decisions never read a sampled alias."""

import numpy as np
import torch

from ..policy import HORIZON
from .design import route
from ..censored.routing import sample
from ..aliases.model import aggregate


@torch.no_grad()
def propose(net, ops, starts, g, stream, style, lottery, meter, *, arm, counts, width=8, chunk=450):
    n = len(ops)*width
    if np.any(ops[:, 0] < 3):
        raise ValueError("training proposals require novel first inputs")
    tokens = np.empty((n, HORIZON), np.uint8)
    lp, alias_lp, entropy, behavior = (np.empty(tokens.shape) for _ in range(4))
    logits = np.empty((n, 16), np.float32)
    first_mass = np.empty((n, 8))
    exact = counts is not None
    if exact != (route(arm, g) != 'native') or (starts == 0).any():
        raise ValueError('inconsistent route or unexposed row')
    if width != 8:
        raise ValueError("fixed group width")
    trace = {"digits": np.zeros((len(ops), 9), np.int64), "slots": np.zeros((len(ops), 8), np.uint8)}
    if exact:
        inputs = ops[:, 0]*8+starts-24
        tickets = counts[inputs]
        state, trace = sample(route(arm, g), tickets, lottery)
        chosen = state.ravel()
        first_mass = np.repeat(tickets/tickets.sum(1, keepdims=True), width, axis=0)
    first_w = np.empty((n, 8))
    for start in range(0, n, chunk):
        rows = slice(start, min(n, start+chunk))
        index = np.arange(rows.start, rows.stop)//width
        ids = np.arange(len(index))
        x = torch.from_numpy(ops[index].astype(np.int64)*8)
        x[:, 0] += torch.from_numpy(starts[index])
        for j in range(HORIZON):
            if j:
                x[:, j] += torch.from_numpy(tokens[rows, j-1] % 8)
            raw = meter.call(net.body, x[:, :j+1])[:, -1]
            logs = aggregate(raw.double()).log_softmax(-1).numpy()
            p = np.exp(logs)
            # Reserve the same stream positions for every continuation in every arm.
            u = stream.random((len(index), 1))
            if j == 0 and exact:
                state = chosen[rows]
                p = first_mass[rows]
                logs = np.log(p)
            else:
                cdf = p.cumsum(axis=-1)
                cdf[:, -1] = 1
                state = (u >= cdf).sum(-1)
            if j == 0:
                first_mass[rows] = p
            w = torch.sigmoid(raw[:, 8:].double()-raw[:, :8].double()).numpy()
            if net.calibrated:
                active = x[:, j] >= 24
                w[active.numpy()] = net.surface[x[active, j]].numpy()
            if not ((w > 0) & (w < 1)).all():
                raise ValueError("alias underflow in sampler")
            if j == 0:
                logits[rows], first_w[rows] = raw.numpy(), w
            prob = w[ids, state]
            bit = style.random(len(ids)) < prob
            tokens[rows, j] = state+8*bit
            lp[rows, j] = logs[ids, state]
            alias_lp[rows, j] = np.where(bit, np.log(prob), np.log1p(-prob))
            behavior[rows, j] = lp[rows, j]+alias_lp[rows, j]
            binary = -w*np.log(w)-(1-w)*np.log1p(-w)
            entropy[rows, j] = (p*(binary-logs)).sum(-1)
    arrays = dict(tokens=tokens, logp=lp+alias_lp, semantic_logp=lp, alias_logp=alias_lp,
                  entropy=entropy, behavior_logp=behavior, first_logits=logits, first_w=first_w,
                  first_mass=first_mass)
    batch = {k: a.reshape(len(ops), width, *a.shape[1:]) for k, a in arrays.items()}
    return {**batch, **trace}
