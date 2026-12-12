"""Two-stage causal sampler. Semantic decisions never read a sampled alias."""

import numpy as np
import torch

from ..policy import HORIZON
from .model import aggregate


@torch.no_grad()
def propose(net, ops, starts, eta, stream, style, meter, *, width=8, chunk=450):
    if eta not in (0., .5):
        raise ValueError("unregistered exploration")
    n = len(ops)*width
    choose = stream.integers(2, size=n, dtype=np.uint8) < 2*eta
    uniform = stream.integers(8, size=n, dtype=np.uint8)
    tokens = np.empty((n, HORIZON), np.uint8)
    lp, alias_lp, entropy, behavior = (np.empty(tokens.shape) for _ in range(4))
    logits = np.empty((n, 16), np.float32)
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
            cdf = p.cumsum(axis=-1)
            cdf[:, -1] = 1
            state = (stream.random((len(index), 1)) >= cdf).sum(-1)
            w = torch.sigmoid(raw[:, 8:].double()-raw[:, :8].double()).numpy()
            if net.calibrated:
                active = x[:, j] >= 24
                w[active.numpy()] = net.surface[x[active, j]].numpy()
            if not ((w > 0) & (w < 1)).all():
                raise ValueError("alias underflow in sampler")
            if j == 0:
                state = np.where(choose[rows], uniform[rows], state)
                logits[rows], first_w[rows] = raw.numpy(), w
            prob = w[ids, state]
            bit = style.random(len(ids)) < prob
            tokens[rows, j] = state+8*bit
            lp[rows, j] = logs[ids, state]
            alias_lp[rows, j] = np.where(bit, np.log(prob), np.log1p(-prob))
            mix = (1-eta)*p[ids, state]+eta/8 if not j else p[ids, state]
            behavior[rows, j] = np.log(mix)+alias_lp[rows, j]
            binary = -w*np.log(w)-(1-w)*np.log1p(-w)
            entropy[rows, j] = (p*(binary-logs)).sum(-1)
    arrays = dict(tokens=tokens, logp=lp+alias_lp, semantic_logp=lp, alias_logp=alias_lp,
                  entropy=entropy, behavior_logp=behavior, first_logits=logits, first_w=first_w,
                  explore=choose, uniform=uniform)
    return {k: a.reshape(len(ops), width, *a.shape[1:]) for k, a in arrays.items()}
