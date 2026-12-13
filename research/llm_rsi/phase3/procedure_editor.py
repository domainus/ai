"""Grow an executable learning rule, with gradient credit through all six passes."""
from dataclasses import dataclass

import numpy as np
import torch

from . import procedure as p
from .domain import seed
from .patches import Author

KEY = 7602
ARMS = ("self", "open", "flat", "schedule", "adam")
MODES = ("informed", "blind")
GRAD, JURY, SCHOOLS = 40, 56, 48


class Writer(Author):
    batch = 6
    window = 512
    distinct = (p.CUES,)
    grammar = (p.CUES, "+-", p.CUES, "+-", "MX", "SL", "123456", "|")

    def write_programs(self, key, g, history):
        script = []
        last = "no tests yet"
        if history:
            script = [r["winner"] for r in history if r["winner"]]
            latest = history[-1]
            last = " ".join(f"{name} {delta:+.2f}" for name, delta in
                            zip(latest["proposals"], latest["gain"], strict=True))
        text = f"""Write a change to how a learner improves itself from noisy preference reports. It uses six passes. A gradient gives each pass an edit. Your code sets WHEN and HOW MUCH of this edit to use as the learner changes. Seek large gains on new panels. Protect confident learners from instability and help stuck learners escape. An accepted change affects all later passes. Use what earlier tests taught.
First choose two different cues from the current pass, each with + to favor high or - to favor low.
U always one, A weight on the reference vote, G agreement with the previous pass, H uniformity of vote magnitudes, S strongest frequency, P power of top ten frequencies, C agreement between reports, R fraction of positive votes, T late pass.
Then combine with M mean for a general change, X multiply to require both. Choose S steep gate or L gentle. Last digit is edit size 1 tiny through 6 very large.
Already accepted gates {' '.join(script) or 'none'}.
Last tests (gate and gain in points) {last}.
Write cue sign cue sign combination steepness size then |."""
        return self.draw(key, g, text)[1]


def decode(record):
    names = [x[:-1] for x in record["raw"]]
    if len(names) != Writer.batch or any(
            not raw.endswith("|") or not p.legal(v) or v[0] == v[2]
            for raw, v in zip(record["raw"], names, strict=True)):
        raise ValueError("invalid gate")
    return names


def derivative(parent, tape, judge):
    """At insertion, the new gate has zero amplitude. One reverse pass prices all edits."""
    shape = (len(tape.flags), p.PASSES, p.WIDTH)
    bump = torch.zeros(shape, requires_grad=True, dtype=p.DT)
    log = []
    h = p.teach(parent, tape, log, bump)
    target = judge(h).mean()
    grad, = torch.autograd.grad(target, bump)
    return torch.stack([item[0].detach() for item in log], 1), grad, target.item()


def propose(parent, names, cues, grad):
    for code in names:
        g = (p.gate(code, cues)[..., None]*grad).sum(0)
        yield parent.append(code, p.RATES[int(code[-1])-1]*g.sign())


@dataclass
class Adam:
    m: object = 0.
    v: object = 0.
    t: int = 0

    def direction(self, grad):
        g = grad.sum(0)
        self.m = .9*self.m+.1*g
        self.v = .999*self.v+.001*g.square()
        self.t += 1
        m, v = self.m/(1-.9**self.t), self.v/(1-.999**self.t)
        return m/(v.sqrt()+1e-8)


def contest(arm, parent, drafts, school, jury, adam=None):
    base = p.start() if arm == "flat" else parent
    cues, grad, fit = derivative(base, *school)
    if arm in ("adam", "schedule"):
        names = ["U+U+ML"+str(i+1) for i in range(len(p.RATES))]
    else:
        names = decode(drafts)
    if arm == "adam":
        direction = adam.direction(grad)
        offers = [base.append(n, lr*direction) for n, lr in zip(names, p.RATES, strict=True)]
    else:
        offers = list(propose(base, names, cues, grad))
    choices = [parent]+offers
    scores = [jury[1](p.teach(child, jury[0])).mean().item() for child in choices]
    if not np.isfinite(scores+[fit]).all():
        raise ArithmeticError("nonfinite score")
    pick = int(np.argmax(scores))
    return choices[pick], dict(parent=parent.key(), source=base.key(), proposals=names, fit=fit,
                               scores=scores, gain=[100*(x-scores[0]) for x in scores[1:]],
                               pick=pick, winner=names[pick-1] if pick else None,
                               child=choices[pick].key())


def compress(program, tape):
    """Replace state-conditional coefficients with their per-pass practice mean."""
    log = []
    p.teach(program, tape, log)
    return p.Program(torch.stack([item[1].mean(0) for item in log]))


def batch(key, split, count, size=SCHOOLS):
    keys = [seed(key, split, i) for i in range(count)]
    tape = p.Tape.make(keys, size)
    return {m:(tape, p.judge(keys, m)) for m in MODES}


def discover(writer, key):
    jury = batch(key, "jury", JURY)
    names = [m+"/"+a for m in MODES for a in ARMS]
    courses = {k: [p.start()] for k in names}
    history = {k: [] for k in names}
    adam = {m:Adam() for m in MODES}
    traces = []
    for g in range(1, p.PASSES+1):
        school = batch(key, f"school{g}", GRAD)
        flat = writer.write_programs(key, g, [])
        draws = dict(flat=flat)
        for m in MODES:
            draws[m] = writer.write_programs(key, g, history[m+"/self"]) if g > 1 else flat
            for a in ARMS:
                k = m+"/"+a
                drafts = draws[m] if a == "self" else flat
                chosen, stats = contest(a, courses[k][-1], drafts, school[m], jury[m], adam[m])
                courses[k].append(chosen)
                history[k].append(stats)
        traces.append(draws)
        print(g, {name:round(max(history[name][-1]["scores"]), 3) for name in names})
    actors = {"start":p.start()}
    for m in MODES:
        path = courses[m+"/self"]
        actors.update({m+f"/G{g}":child for g, child in enumerate(path)})
        actors[m+"/mean"] = compress(path[-1], jury[m][0])
        for a in ARMS[1:]:
            actors[m+"/"+a] = courses[m+"/"+a][-1]
    registry = {child.key():child for course in courses.values() for child in course}
    registry.update({c.key():c for c in actors.values()})
    labels = {k:v.key() for k, v in actors.items()}
    result = dict(seed=key, labels=labels, history=history, draws=traces,
                  programs={k:v.describe() for k, v in registry.items()})
    return result
