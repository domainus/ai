"""An independent mixture switch for each candidate. Keep all future prefixes causal."""

import numpy as np
import torch

from ..policy import HORIZON
from ..exploration.sample import lattice


@torch.no_grad()
def propose(net, ops, starts, eta, stream, meter, *, n=8, chunk=450):
    if eta.shape != (len(ops),) or not np.isin(eta, [0., .5]).all():
        raise ValueError("exploration must use a registered dyadic rate")
    total = len(ops)*n
    # All arms consume the same draws even when they use only one branch.
    choose = stream.integers(2, size=total, dtype=np.uint8) < 2*np.repeat(eta, n)
    uniform = stream.integers(16, size=total, dtype=np.uint8)
    tokens = np.empty((total, HORIZON), np.uint8)
    logp, entropy = (np.empty_like(tokens, dtype=float) for _ in range(2))
    logits = np.empty((total, 16), np.float32)
    mass = np.empty_like(logits, dtype=float)
    behavior = np.empty(total)
    for begin in range(0, total, chunk):
        rows = slice(begin, min(total, begin+chunk))
        index = np.arange(rows.start, rows.stop)//n
        ids = np.arange(len(index))
        x = torch.from_numpy(ops[index].astype(np.int64)*8)
        x[:, 0] += torch.from_numpy(starts[index])
        for j in range(HORIZON):
            if j:
                x[:, j] += torch.from_numpy(tokens[rows, j-1] % 8)
            raw = meter.call(net, x[:, :j+1])[:, -1]
            lp = raw.double().log_softmax(-1)
            prob = lp.exp().numpy()
            cdf = prob.cumsum(axis=-1)
            cdf[:, -1] = 1.
            draw = (stream.random((len(ids), 1)) >= cdf).sum(-1)
            if not j:
                logits[rows], mass[rows] = raw.numpy(), lattice(cdf)
                draw = np.where(choose[rows], uniform[rows], draw)
                weight = eta[index, None]
                mix = (1-weight)*mass[rows]+weight/16
                behavior[rows] = np.log(mix[ids, draw])
            tokens[rows, j] = draw
            logp[rows, j] = lp.numpy()[ids, draw]
            entropy[rows, j] = -(prob*lp.numpy()).sum(-1)
    arrays = dict(tokens=tokens, logp=logp, entropy=entropy, first_logits=logits,
                  first_mass=mass, behavior_first_logp=behavior, explore=choose, uniform=uniform)
    return {k: v.reshape(len(ops), n, *v.shape[1:]) for k, v in arrays.items()}
