"""A small trainable program for six passes over fixed noisy observations."""
from dataclasses import dataclass

import numpy as np
import torch

from . import gradient_tape as gt
from .domain import seed
from .pilot import digest

D, VOTES, BITS, Q = 12, 9, 10, .9
P = 1 << BITS
N, PASSES, WIDTH = 24, 6, 10
DT = torch.float64
CUES = "UAGHSPCRT"
RATES = (.08, .16, .24, .36, .54, .81)


def tensor(x):
    return torch.as_tensor(x, dtype=DT)


def normalize(x):
    return x/torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp(min=1e-12)


def walsh(x):
    """Autodiff-friendly version with no dense change-of-basis matrix."""
    shape = x.shape
    stride = 1
    while stride < shape[-1]:
        left, right = x.reshape(len(x), -1, 2, stride).unbind(-2)
        x = torch.stack((left+right, left-right), dim=-2)
        stride *= 2
    return x.reshape(shape)


def collect(key, b, role):
    f = gt.channel(seed(key, "panel"), BITS, VOTES)
    batch, _ = gt.draw(seed(key, role), f, b, N, D, Q)
    return batch


@dataclass(frozen=True)
class Tape:
    flags: torch.Tensor
    edges: torch.Tensor

    @classmethod
    def make(cls, keys, b):
        reports = [collect(k, b, "fit") for k in keys]
        z = torch.tensor(np.stack([t.flags.ravel() for t in reports]))
        x = tensor(np.stack([t.gradients for t in reports]))
        unit = normalize(x)*D**.5
        plain = x@x.mT
        angle = unit@unit.mT
        eye = torch.eye(N, dtype=DT)
        def kernel(y):
            y = y*(1.-eye)
            # Normalize per panel. Each report has unit total squared weight on average.
            return y/y.square().sum(-1).mean((1, 2)).sqrt()[:, None, None, None]
        layers = [plain, angle]
        for penalty in (.25, 1.):
            layers.append(torch.linalg.solve(eye+angle*(penalty/D), angle))
        return cls(z, torch.stack([kernel(y) for y in layers], 0).flatten(1))


@dataclass(frozen=True)
class Blind:
    flags: torch.Tensor
    gram: torch.Tensor

    def __call__(self, h):
        a = h.gather(1, self.flags).reshape(self.gram.shape[:-1])
        return (a*(self.gram@a[..., None])[..., 0]).mean((1, 2))*np.pi/(2*Q**2*(N-1))


@dataclass(frozen=True)
class Informed:
    truth: torch.Tensor

    def __call__(self, h):
        return (h*self.truth).mean(1)


def judge(keys, mode):
    if mode == "blind":
        reports = [collect(k, 32, "judge").edges() for k in keys]
        return Blind(torch.tensor(np.stack([r.flags.ravel() for r in reports])),
                     tensor(np.stack([r.gram for r in reports])))
    if mode == "informed":
        return Informed(tensor(np.stack([gt.channel(seed(k, "panel"), BITS, VOTES) for k in keys])))
    raise ValueError(mode)


@dataclass(frozen=True)
class Program:
    schedule: torch.Tensor
    terms: tuple = ()

    def describe(self):
        return dict(schedule=self.schedule.tolist(),
                    terms=[(name, v.tolist()) for name, v in self.terms])

    def key(self):
        return digest(self.describe())

    @classmethod
    def restore(cls, payload):
        program = cls(tensor(payload["schedule"]))
        if program.schedule.shape != (PASSES, WIDTH):
            raise ValueError("bad schedule")
        for code, v in payload["terms"]:
            program = program.append(code, tensor(v))
        if program.key() != digest(payload):
            raise ValueError("program did not round trip")
        return program

    def append(self, code, delta):
        if not legal(code) or tuple(delta.shape) != (PASSES, WIDTH):
            raise ValueError("bad edit")
        return Program(self.schedule, self.terms+((code, delta.detach()),))

    def at(self, t, cues):
        head = self.schedule[t].expand(len(cues), -1)
        for code, values in self.terms:
            head = head+gate(code, cues)[:, None]*values[t]
        return head


def start():
    return Program(tensor([[.1, 0., 0., 0., 0., -1.386, -.2, 0., 0., 0.]]*PASSES))


def legal(code):
    return (len(code) == 7 and code[0] in CUES and code[2] in CUES
            and code[1] in "+-" and code[3] in "+-" and code[4] in "MX"
            and code[5] in "SL" and code[6] in "123456")


def gate(code, cues):
    if not legal(code):
        raise ValueError(code)
    def factor(i):
        x = cues[..., CUES.index(code[i])]
        if code[i] == "U":
            return x
        direction = 1. if code[i+1] == "+" else -1.
        return 2*torch.sigmoid(x*direction*(3 if code[5] == "S" else 1))
    u, v = factor(0), factor(2)
    return (u+v)/2 if code[4] == "M" else u*v


def observations(h, old, spectrum, agreement, t):
    one = torch.ones_like(agreement)
    a = h.mean(1)
    cross = (h*old).mean(1)
    return torch.stack([one, (a-.45)*3, (cross-.75)*4, (h.abs().mean(1)-.9)*10,
                        (spectrum.abs().amax(1)-4.)*.8,
                        (spectrum.abs().topk(10, 1).values.square().mean(1)-12.)/8,
                        (agreement-.25)*4, (h.sign().mean(1)-.4)*2,
                        one*(t-2.5)/2.5], 1).clamp(-3., 3.)


def teach(program, data, trace=None, bump=None):
    """No labels or validation queries. Each call starts at the reference rule."""
    z = data.flags
    batch = len(z)
    state = torch.ones((batch, P), dtype=DT)
    previous = state
    spec = torch.zeros_like(state)
    agreement = torch.zeros(batch, dtype=DT)
    peer = torch.ones(z.shape, dtype=DT)
    past = torch.zeros_like(peer)
    for t in range(PASSES):
        cues = observations(state, previous, spec, agreement, t)
        theta = program.at(t, cues)
        if bump is not None:
            theta = theta+bump[:, t]
        weights = theta[:, :4].softmax(1)
        coefficients = data.edges.reshape(4, batch, -1).permute(1, 0, 2)
        kernel = torch.bmm(weights[:, None], coefficients).reshape(-1, N, N)
        local = torch.bmm(kernel, peer.reshape(-1, N, 1)).reshape(z.shape)
        c, a, gain, remove, memory, skip = theta[:, 4:].split(1, -1)
        temp = 1+4*torch.sigmoid(c)
        anchor = .2+1.25*torch.sigmoid(a)
        scale = .2+4*torch.sigmoid(gain)
        msg = local+.6*torch.tanh(memory)*past
        totals = torch.zeros_like(state).scatter_add(1, z, msg)
        strength = walsh(normalize(totals))
        v = (temp*strength).clamp(-60, 60)
        ratio = v.sinh()/(v.cosh()+(P/VOTES-1)*(temp.square()/2).exp())
        raw = normalize(ratio)
        fixed = torch.cat((torch.maximum(raw[:, :1], anchor), raw[:, 1:]), 1)
        y = torch.tanh(scale*walsh(normalize(fixed)))
        previous = state
        state = P**.5*normalize(y+.5*torch.tanh(skip)*previous)
        spec = strength
        agreement = (peer*local).mean(1)
        peer = state.gather(1, z)-.55*torch.tanh(remove)*msg
        past = msg
        if trace is not None:
            trace.append((cues, theta, state))
    return state
