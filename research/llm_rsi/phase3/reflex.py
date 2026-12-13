"""Differentiate through learning a solver and an imperfect grader together."""
from dataclasses import dataclass

import numpy as np
import torch

from . import advisers as adv
from .profile_batch import unit as normalize
from .patches import Author

D, SOURCES, PER, HORIZON = 12, 12, 10, 6
DIRECTIONS, WHEN = "GMSDAWR", "OELCXPHT"
DTYPE = torch.float64
EPS = 1e-8


class Writer(Author):
    window = 384
    grammar = (DIRECTIONS, WHEN)*4+("|",)
    distinct = (DIRECTIONS,)

    def program(self, key):
        prompt = """Design an optimizer to learn how much to trust a noisy panel of judges while fitting a solution. It also has to revise its own parameters on the next gradient. Six steps, nonconvex objective. Choose four direction and gate pairs. Each pair adds a learnable signed coefficient times a direction times its gate to normalized gradient descent.
Directions: G current gradient, M momentum, S soft sign, D gradient change, A Adam, W shrink weights, R gradient perpendicular to weights. Use different directions.
Gates: O always, E early, L late, C agrees with momentum, X large gradient, P aligned with weights, H large weight, T agrees with previous gradient.
Seek useful changes to the direction, convergence and step size. Write four pairs then |."""
        trace = self.draw(key, "optimizer", prompt)[1]
        return tuple(word[i:i+2] for word in trace["raw"] for i in range(0, 8, 2)), trace


@dataclass
class Batch:
    reports: torch.Tensor
    calibration: torch.Tensor
    holdout: torch.Tensor
    target: torch.Tensor


def panel(key, n, per=PER, d=D, count=SOURCES):
    rng = np.random.default_rng(key)
    truth = normalize(rng.normal(size=(n, d)))
    quality = adv.sources(rng, n, count)
    coins = rng.random((n, count, 2*per+1))
    answers = np.where(coins < (1+quality[:, :, None])/2, 1., -1.)
    x = rng.normal(size=(n, count, 2*per, d))
    response = answers[:, :, 1:]*np.sign((x*truth[:, None, None, :]).sum(-1))
    tape = x*response[..., None]
    return Batch(*(torch.as_tensor(a, dtype=DTYPE) for a in
                   (tape[:, :, :per], answers[:, :, 0], tape[:, :, per:], truth)))


def rms(x):
    return (x.square().mean(-1, keepdim=True)+EPS).sqrt()


def unit(x):
    return x/(x.square().sum(-1, keepdim=True)+EPS).sqrt()


def grad(w, data):
    """Derivative of summed negative log probability under the fitted model."""
    x = data.reports
    p = x.shape[-1]
    z = w[..., p:, None]
    a = (x*w[..., None, None, :p]).sum(-1)
    both = torch.tanh(a+z)
    g = ((torch.tanh(a)-both)[..., None]*x).sum((-3, -2))
    h = (torch.tanh(z)-both).sum(-1)+torch.tanh(z[..., 0])-data.calibration
    return torch.cat((g, h), -1)


@dataclass
class State:
    prev: torch.Tensor
    mom: torch.Tensor
    square: torch.Tensor


def initial(w):
    zero = torch.zeros_like(w)
    return State(zero, zero, zero)


def update(code, rule, w, g, state, step, radius):
    """The same dimension-free program at both levels. g points uphill."""
    m = .8*state.mom+.2*g
    v = .95*state.square+.05*g.square()
    a = g/rms(g)
    avg = m/rms(m)
    pos = w/rms(w)
    lag = state.prev/rms(state.prev)
    adam = m/(1-.8**step)/(v/(1-.95**step)+EPS).sqrt()
    ortho = a-pos*(a*pos).mean(-1, keepdim=True)
    t = (step-1)/(HORIZON-1)
    dirs = dict(zip(DIRECTIONS, (a, avg, a.tanh(), a-lag, adam, pos, ortho), strict=True))
    gates = dict(zip(WHEN, (1., 1-t, t, torch.tanh(a*avg), a.tanh().square(),
                           torch.tanh(a*pos), pos.tanh().square(), torch.tanh(a*lag)), strict=True))
    terms = torch.stack([dirs[d]*gates[k] for d, k in code], -2)
    if isinstance(rule, str):
        direction = {"start":a, "adam":adam, "momentum":avg}[rule]
    else:
        delta = (terms*rule[..., :, None]).sum(-2)
        direction = a+3*torch.tanh(delta/3)
    return w-radius*direction/np.sqrt(w.shape[-1]), State(g, m, v)


def solver(code, rule, data, radius=1.):
    w = torch.cat((torch.zeros_like(data.target), .5*data.calibration), -1)
    state = initial(w)
    for step in range(1, HORIZON+1):
        w, state = update(code, rule, w, grad(w, data), state, step, radius)
    return w


def objective(w, data, mode):
    d = data.reports.shape[-1]
    u, z = unit(w[..., :d]), w[..., d:, None]
    if mode == "strong":
        return (u*data.target).sum(-1)
    if mode != "blind":
        raise ValueError(mode)
    # New answers, same sources. Magnitude is meaningful for the confidence estimate.
    margin = (data.holdout*u[..., None, None, :]).sum(-1)
    def logcosh(x):
        return torch.logaddexp(x, -x)-np.log(2)
    return (logcosh(margin+z)-logcosh(margin)-logcosh(z)).mean((-2, -1))


def reward(code, rule, data, mode):
    return objective(solver(code, rule, data), data, mode)


def derivative(code, rule, data, mode):
    w = rule.detach().requires_grad_(True)
    loss = -reward(code, w, data, mode)
    g, = torch.autograd.grad(loss.sum(), w)
    if not torch.isfinite(g).all():
        raise ArithmeticError("nonfinite gradient")
    return g
