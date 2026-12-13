"""Public programs that pool a gradient and the evidence for their next instruction."""

from dataclasses import dataclass
from math import sqrt

import numpy as np

from . import belief, curator as c
from .domain import seed

P = c.ACTORS
INDEX = np.arange(P)
MEAN = .65
RANK = 6
START = ()


def apply(program, a):
    """One instruction averages a source with a signed translate, fully or halfway."""
    out = a
    for shift, sign, hard in program:
        t = .5 if hard else .25
        out = (1-t)*out + sign*t*out[..., INDEX ^ shift]
    return out


def span(program):
    offsets = [0]
    for d, sign, hard in program:
        if not 0 < d < P or sign not in (-1,1) or hard not in (0,1) or d in offsets:
            raise ValueError("dependent or malformed instruction")
        offsets += [j^d for j in offsets]
    return np.asarray(offsets)


def planted(key):
    rng = np.random.default_rng(seed("signed-structure",key))
    code = ()
    while len(code) < RANK:
        d = int(rng.integers(1,P))
        if d not in span(code):
            code += ((d, int(rng.choice([-1,1])), 1),)
    return code


def weights(key, hidden):
    """Each population gets fresh zero-mean signed residuals, even on the same tags."""
    rng = np.random.default_rng(seed("signed-ratings", key))
    z = apply(hidden, rng.normal(size=P))
    return MEAN*c.START + sqrt(P*(1-MEAN**2))*c.unit(z-z.mean())


def walsh(x):
    """Unscaled Walsh transform along the last axis."""
    if x.shape[-1]!=P:
        raise ValueError("transform size")
    a = x.astype(float, copy=True)
    step = 1
    while step<P:
        v = a.reshape(-1,2,step)
        b, d = v[:,0].copy(), v[:,1].copy()
        v[:,0], v[:,1] = b+d, b-d
        step *= 2
    return a


def gradient(tape):
    return tape.gradient(c.START)


def cross(x, y):
    """Sum_i x[i] y[i xor d] at every d."""
    return walsh(walsh(x)*walsh(y))/P


def constrain(program, delta):
    if callable(program):
        return program(delta)
    return apply(program, delta)


def train(program, tape, steps=4):
    """Rebuild a population's source weights without any previously fitted parameters."""
    w = c.START
    if not tape.data.size:
        return w
    # Keep the mean, project the centered update and scale the prior by noise energy.
    residual = constrain(program, (INDEX==0).astype(float)-1/P)
    energy = residual@residual / (1-1/P)
    prior = .022*energy
    step = P/(4*tape.data.size+prior*P)
    for _ in range(steps):
        z = w + step*(tape.gradient(w)+MEAN*prior)
        h = constrain(program, z-z.mean())
        w = sqrt(P)*c.unit(z.mean()+h)
    return w


@dataclass(frozen=True)
class School:
    law: np.ndarray
    first: c.Tape
    second: c.Exercises
    initial: dict

    def complete(self, program):
        w = train(program, self.first)
        fresh, info = solve(self.second, w)
        return self.first.append(fresh), fresh, info


def solve(lab, w):
    score = belief.beliefs(lab.graph, belief.views(lab,w))
    answers, work = belief.search(lab.graph,score,gap=True)
    lesson = lab.lessons(answers[:,0])
    tape = c.Tape(lesson.reports, c.unit(lesson.moment()))
    return tape, dict(count=tape.data.size, used=int(work.sum()))


def school(key, hidden, n=8):
    law = weights(key,hidden)
    first, info = solve(c.exercises((key,0), law, n)[0], c.START)
    second = c.exercises((key,1), law, n, sites=20, width=32)[0]
    return School(law, first, second, info)


def evidence(first, second):
    a = c.unit(gradient(first))
    b = c.unit(gradient(second))
    # Cross-partition agreement and pooled autocorrelation are distinct noisy estimates.
    both = c.unit(a+b)
    return np.stack([cross(a,b),cross(both,both)])


def proposals(program, writer, fresh, pooled, count=12):
    """Only the program passed as writer can pool evidence across related shifts."""
    data = apply(writer,np.vstack([pooled,fresh]))
    used = span(program)
    allowed = np.ones(P,bool)
    allowed[used] = False
    order = []
    for j in range(count):
        series = data[j%4]
        if not series.any():
            series = data[1]
        pick = int(np.argmax(np.where(allowed, abs(series), -np.inf)))
        if not allowed[pick]:
            raise ValueError("candidate exhaustion")
        allowed[pick^used] = False
        order.append(pick)
    return order, data[:,order].T


def utility(tape, w):
    if not tape.data.size:
        return 0.
    return float((c.unit(tape.data.combine(w))*tape.target).sum()/tape.data.size)
