"""Use the same update function on solver matrices and on its own coefficients."""
from math import sqrt

import torch
from torch.nn.functional import silu

from . import shuttle_ballot as ballot


def rms(x):
    return (x.square().mean()+1e-20).sqrt()


def unit(x):
    return x/rms(x)


def polar(x):
    """Four smooth Newton-Schulz steps, then match RMS."""
    wide = x.size(0) <= x.size(1)
    y = (x if wide else x.T)/x.norm().clamp_min(1e-12)
    for _ in range(4):
        y = 1.5*y-.5*(y@y.T)@y
    return unit(y if wide else y.T)


def mix(phi, x, g, m, scale, adam, step):
    p, u = unit(g), unit(m)
    tau = x.new_tensor(min(1., step/7))
    features = torch.stack((tau*0+1, tau, 1/(1+8*tau), torch.log(rms(x)+1e-5)/4,
                            1-rms(adam), (p*u).mean(), torch.log(rms(g)/rms(scale)+.001)/2))
    choices = torch.stack((adam, unit(g/scale), p, u, polar(g), polar(m), unit(x)), -1)
    return adam+choices@(phi@features).tanh()


def advance(rule, x, g, state, rate):
    count, m, v = state
    beta = .1/(1-.9**(count+1)) if count else 1.
    m = m*(1-beta)+g*beta
    v = v*(count/(count+1))+g.square()/(count+1)
    scale = (v+1e-14).sqrt()
    adam = m/scale
    if isinstance(rule, torch.Tensor):
        d = mix(rule, x, g, m, scale, adam, count)
    elif rule == "adam":
        d = adam
    elif rule == "polar":
        d = polar(g+m)
    elif rule == "gradient":
        d = unit(g)
    else:
        raise ValueError("unknown optimizer")
    return x-rate*d, (count+1, m, v)


def initial(dim, hidden, key):
    rng = torch.Generator().manual_seed(key)
    return tuple((torch.randn(a, b, generator=rng)/sqrt(a)).requires_grad_()
                 for a, b in ((dim, hidden), (hidden, 1)))


def scores(w, x):
    a, b = w
    return (silu(x@a)@b).reshape(-1, 2).sum(1)


def loss(w, batch):
    return ballot.cost(scores(w, batch[0]), *batch[1:])


def pupil(rule, data, key, *, learn=False, rate=.008, hidden=24, start=None):
    """Only the rule survives a reset. Gradients can pass through the full fit."""
    w = initial(data[0][0].size(1), hidden, key) if start is None else start
    states = [(0, 0, 0)]*2
    for batch in data:
        grad = torch.autograd.grad(loss(w, batch), w, create_graph=learn)
        with torch.set_grad_enabled(learn):
            w, states = zip(*(advance(rule, x, g, state, rate)
                              for x, g, state in zip(w, grad, states, strict=True)))
        if not learn:
            w = tuple(x.requires_grad_() for x in w)
    return tuple(w)
