"""Audit teacher-forced prefixes and all continuation logits without calling the sampler."""

import numpy as np
import torch

from ..aliases.model import Transformer
from ..policy import rng
from ..prepare import require


def fields(p, w, state, bit):
    idx = np.arange(len(state)), state
    semantic = np.log(p[idx])
    alias = np.log(np.where(bit, w[idx], 1-w[idx]))
    joint = np.column_stack((p*(1-w), p*w))
    entropy = -(joint*np.log(joint)).sum(-1)
    return semantic, alias, entropy


def check_logs(data, t, sem, alias, entropy):
    errors = []
    for field, value in (("semantic_logp", sem), ("alias_logp", alias), ("entropy", entropy),
                         ("logp", sem+alias), ("behavior_logp", sem+alias)):
        actual = data[field]
        require(actual.shape == (900, 8, 10) and actual.dtype == np.float64, f"layout {field}")
        error = float(np.max(np.abs(actual[..., t].ravel()-value)))
        require(error < 1e-11, f"prefix {t} {field}")
        errors.append(error)
    return max(errors)


@torch.no_grad()
def verify(data, source, domain, seed, g):
    """Check all nine continuation slots including sampled padding after the active target."""
    tokens = data["tokens"]
    require(tokens.shape == (900, 8, 10) and tokens.dtype == np.uint8 and (tokens < 16).all(),
            "continuation token range")
    ids = np.repeat(data["ops"].astype(np.int64)*8, 8, axis=0)
    ids[:, 0] += np.repeat(data["starts"], 8)
    symbols = tokens.reshape(-1, 10)
    ids[:, 1:] += symbols[:, :-1] % 8
    require((ids[:, 1:] < 24).all(), "nonadditive continuation")
    inputs = torch.from_numpy(ids)

    def tape(kind):
        cube = rng(domain+"-"+kind, seed, g).random((16, 10, 450))
        return cube.transpose(0, 2, 1).reshape(-1, 10)

    residues, aliases = tape("sample"), tape("surface")
    max_error = 0.
    for t in range(1, 10):
        # Rebuild contexts from the saved preceding residues and the public operators.
        raw = torch.cat([Transformer.forward(source, chunk)[:, -1, :16]
                         for chunk in inputs[:, :t+1].split(450)])
        require(not source.offset[inputs[:, t]].any(), "unexpected suffix offset")
        z = raw.double().numpy()
        mass = np.exp(z-z.max(axis=1, keepdims=True))
        pairs = mass[:, :8]+mass[:, 8:]
        w = mass[:, 8:]/pairs
        p = pairs/pairs.sum(axis=1, keepdims=True)
        cdf = np.cumsum(p, axis=1)[:, :-1]
        state = (residues[:, t, None] >= cdf).sum(1)
        bit = aliases[:, t] < w[np.arange(len(p)), state]
        require(np.array_equal(state+8*bit, symbols[:, t]), f"continuation action {t}")
        max_error = max(max_error, check_logs(data, t, *fields(p, w, state, bit)))
    return max_error
