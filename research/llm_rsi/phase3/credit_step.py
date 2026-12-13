"""Credit for training an optimizer that starts over on separate evidence."""
from dataclasses import dataclass
import json

import torch

from . import reflex as r
from .domain import HERE, seed

STUDENT = tuple(json.loads((HERE/"reflex-7801.json").read_text())["code"])
RADIUS = .10


@dataclass
class Episode:
    start: torch.Tensor
    practice: tuple
    grade: r.Batch


def cohorts(key, count, size):
    raw = r.panel(key, count*size)
    return r.Batch(*(x.reshape(count, size, *x.shape[1:]) for x in vars(raw).values()))


def episode(key, count, size, marks):
    rng = torch.Generator().manual_seed(seed(key, "start") % 2**63)
    # Half blank, half new small perturbations. No learned state crosses episodes.
    w = torch.randn((count, len(STUDENT)+1), generator=rng, dtype=r.DTYPE)
    w = .2*r.unit(w)
    w[::2] = 0
    practice = tuple(cohorts(seed(key, "reports", i), count, size) for i in (1, 2))
    return Episode(w, practice, cohorts(seed(key, "grade"), count, marks))


def fit(params, data):
    """The extra parameter sets a common initial offset of the source logits."""
    z = .5*data.calibration+2*params[:, -1, None, None]
    w = torch.cat((torch.zeros_like(data.target), z), -1)
    state = r.initial(w)
    for t in range(1, r.HORIZON+1):
        w, state = r.update(STUDENT, params[:, None, :-1], w, r.grad(w, data), state, t, 1.)
    return w


def marks(params, data, mode):
    return r.objective(fit(params, data), data, mode).mean(-1)


def teach(code, teacher, task, mode, *, train=False, swap=False):
    """Two actual updates of the child's optimizer. Differentiate through the second gradient."""
    w = task.start.detach().requires_grad_(True)
    state = r.initial(w)
    for t, tape in enumerate(task.practice, 1):
        g, = torch.autograd.grad(-marks(w, tape, mode).sum(), w, create_graph=train and t == 2)
        if swap:
            g = torch.roll(g, 1, 0)
        w, state = r.update(code, teacher, w, g, state, t, RADIUS)
    return w if train else w.detach()


def proposal(code, current, task, mode):
    teacher = current.detach().requires_grad_(True)
    child = teach(code, teacher, task, mode, train=True)
    loss = -marks(child, task.grade, mode).sum()
    g, = torch.autograd.grad(loss, teacher)
    if not torch.isfinite(g).all():
        raise ArithmeticError("nonfinite teacher gradient")
    return g


def exam(code, teacher, task, mode):
    child = teach(code, teacher, task, mode)
    return marks(child, task.grade, mode).mean().item()
