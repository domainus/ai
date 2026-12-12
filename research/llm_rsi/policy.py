"""Causal transducer. Sampling consumes instructions and past outputs only."""

from collections import Counter
from functools import wraps
from math import prod

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from research.polar_opt.harness_tier2_lm import ModelConfig, Transformer

from .records import digest, encode, save

HORIZON = 10
SHAPE = ModelConfig(vocab_size=64, width=32, layers=2, heads=4, hidden=72,
                    sequence_length=HORIZON, batch_size=65)


def rng(*tags):
    """Domain-separated, stable streams. No Python randomized hashes."""
    return np.random.Generator(np.random.PCG64(int(digest(encode(tags)), 16)))


def deterministic(fn):
    @wraps(fn)
    def execute(*args, **kwargs):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with sdpa_kernel(SDPBackend.MATH):
            return fn(*args, **kwargs)
    return execute


def cost(t):
    d, h, l, v = SHAPE.width, SHAPE.hidden, SHAPE.layers, SHAPE.vocab_size
    return 2 * t * (l * (4 * d * d + 3 * d * h + 2 * t * d) + d * v)


S = cost(HORIZON)
F = sum(map(cost, range(1, HORIZON + 1)))
BUDGET = 8064 * F


class Meter:
    """Record sequence counts at actual forward and backward boundaries."""

    def __init__(self):
        self.forward = Counter()
        self.backward = Counter()

    def call(self, net, inputs):
        batch, t = inputs.shape
        output = net(inputs)
        self.forward[t] += batch
        if output.requires_grad:
            def record(grad):
                self.backward[t] += batch
            output.register_hook(record)
        return output[..., :16]

    def report(self, expected):
        flops = sum(cost(t) * (n + 2 * self.backward[t]) for t, n in self.forward.items())
        if flops != expected:
            raise ValueError(f"wrong dense FLOP count: {flops} vs {expected}")
        return {"forward": dict(self.forward), "backward": dict(self.backward), "flops": flops}


def new_model(seed):
    torch.manual_seed(seed)
    return Transformer(SHAPE)


def checkpoint(net, path):
    save(path, **{name: param.detach().numpy() for name, param in net.state_dict().items()})


def restore(path):
    net = new_model(0)
    with np.load(path, allow_pickle=False) as data:
        state = {key: torch.from_numpy(data[key]) for key in data}
    expected = net.state_dict()
    if any(t.dtype != torch.float32 or t.shape != expected[k].shape or not t.isfinite().all()
           for k, t in state.items()):
        raise ValueError("invalid model tensor")
    net.load_state_dict(state, strict=True)
    return net.eval()


def inputs(ops, actions):
    prev = np.zeros_like(ops)
    prev[:, 1:] = actions[:, :-1] % 8
    return torch.from_numpy((ops * 8 + prev).astype(np.int64))


def active(lengths):
    return np.arange(HORIZON)[None, :] < lengths[:, None]


@torch.no_grad()
def rollout(net, ops, n, stream, meter, *, chunk=504, reference=None):
    """Full-prefix ancestral sampling. Optional diagnostics use a separate meter."""
    size = (len(ops), n, HORIZON)
    flat = (prod(size[:2]), HORIZON)
    tok = np.empty(flat, np.uint8)
    logp = np.empty(flat, np.float64)
    entropy = np.empty(flat, np.float64)
    kl = np.empty(flat, np.float64) if reference is not None else None
    for i in range(0, len(tok), chunk):
        rows = slice(i, min(i + chunk, len(tok)))
        ids = np.arange(rows.start, rows.stop) // n
        x = torch.from_numpy(ops[ids].astype(np.int64) * 8)
        for j in range(HORIZON):
            if j:
                x[:, j] += torch.from_numpy(tok[rows, j - 1] % 8)
            lp = meter.call(net, x[:, :j + 1])[:, -1].double().log_softmax(-1)
            prob = lp.exp()
            entropy[rows, j] = -(prob * lp).sum(-1).numpy()
            cdf = np.cumsum(prob.numpy(), axis=1)
            cdf[:, -1] = 1
            draw = (stream.random((len(ids), 1)) >= cdf).sum(axis=1)
            tok[rows, j] = draw
            logp[rows, j] = lp.numpy()[np.arange(len(ids)), draw]
            if reference is not None:
                base = reference(x[:, :j + 1])[:, -1, :16].double().log_softmax(-1)
                kl[rows, j] = (prob * (lp - base)).sum(-1).numpy()
    out = {"tokens": tok, "logp": logp, "entropy": entropy}
    if kl is not None:
        out["kl"] = kl
    return {k: a.reshape(size) for k, a in out.items()}


@torch.no_grad()
def path_mass(net, ops, lengths, target):
    """Sum over the two aliases at each step on the sole valid semantic path."""
    x = inputs(ops, target)
    probs = []
    for j in range(HORIZON):
        lp = net(x[:, :j + 1])[:, -1, :16].double().log_softmax(-1)
        state = target[:, j] % 8
        probs.append(lp.exp().numpy()[np.arange(len(ops))[:, None], np.stack((state, state + 8), 1)])
    aliases = np.stack(probs, axis=1)
    p = np.where(active(lengths), aliases.sum(axis=2), 1.).prod(axis=1)
    return p, aliases
