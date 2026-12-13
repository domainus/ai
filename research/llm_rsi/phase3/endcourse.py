"""Public 17C screen. Change one pair with the whole remaining course held fixed."""
from dataclasses import dataclass
import json
from random import Random

import numpy as np

from . import swap_panel as sp, swap_screen as sc
from .domain import HERE, seed
from .swap_monitor import RUNGS

# Selected on the retired 17A screen, before the course experiment. Local is in this span.
def expand(x):
    l, m, g, _, s, _, _, a, w, _, h, c, j, f, _ = x.T
    return np.column_stack([l, m, s, h, c, j, f, abs(a), h*c, m*h*c, h*c*s,
                            m*f, m*s, h*c*m*s, f*s, m*g, g, s*j, w])


def prior():
    w = np.zeros(19)
    w[[1, 2, 3, 4]] = [.6, .06, .06, .06]
    return w


@dataclass
class Lesson:
    x: np.ndarray
    y: np.ndarray

    @classmethod
    def build(cls, case):
        x = expand(case.x)
        ref = sp.local(case.x).argmax()
        # Choosing ref itself buys the baseline twice. Its zero contrast is an explicit abstention.
        return cls(x-x[ref], case.gains-case.gains[ref])


def sample(pool, n, key):
    return [Lesson.build(c) for c in Random(key).sample(pool, n)]


def marginal(w, h, lesson):
    return sp.options(w, h, lesson.x, lesson.y)[0]


def fit(lessons, actions, start, omit=None):
    x = np.array([l.x[i] for t, (l, i) in enumerate(zip(lessons, actions, strict=True)) if t != omit])
    y = np.array([l.y[i] for t, (l, i) in enumerate(zip(lessons, actions, strict=True)) if t != omit])
    x = x.reshape(len(y), len(start))
    h = np.linalg.inv(np.eye(len(start))+x.T@x)
    return h@(start+x.T@y), h


def init(lessons, start):
    w, h = start.copy(), np.eye(len(start))
    actions = []
    for item in lessons:
        x = item.x
        k = int((x@w+np.sqrt(np.maximum(0, (x@h*x).sum(1)))).round(9).argmax())
        actions.append(k)
        w, h = sp.update(w, h, x[k], item.y[k])
    return actions


def risk(w, target, gram):
    d = w-target
    return ((d@gram)*d).sum(-1)


def correct(lessons, actions, start, terminal, objective):
    """Privileged block-coordinate search, with the same menu for prefix and whole-course grading."""
    result = list(actions)
    changed = 0
    for i, lesson in enumerate(lessons):
        if terminal:
            w, h = fit(lessons, result, start, i)
        else:
            w, h = fit(lessons[:i], result[:i], start)
        loss = objective(marginal(w, h, lesson)).round(9)
        best = int(loss.argmin())
        if loss[best] < loss[result[i]]:
            result[i] = best
            changed += 1
    return result, changed


def projection(delay):
    """Conditional means under iid draws with replacement from this empirical block distribution."""
    mass = np.bincount(delay, minlength=5)[:5]/len(delay)
    p = np.array([1.0])
    by_rung = []
    for k in range(1, max(RUNGS)+1):
        p = np.convolve(p, mass)[:5]
        if k in RUNGS:
            by_rung.append(float(p.sum()))
    singleton = 386427369/479001600
    cutoff = max((k for k, y in zip(RUNGS, by_rung) if singleton*y >= .5), default=0)
    return [int(delay.sum()), float(np.mean(by_rung)), cutoff]


def full_fit(pool, start):
    rows = [Lesson.build(c) for c in pool]
    x = np.vstack([r.x for r in rows])
    y = np.concatenate([r.y for r in rows])
    gram = np.eye(len(start))+x.T@x
    return np.linalg.solve(gram, x.T@y+start), gram


def screen():
    cases = [sp.Case.full(sc.trial_key(i)) for i in range(2048)]
    pool = [c for c in cases[:768] if len(c.x)]
    panel = sp.Batch(cases[1024:])
    test = expand(panel.x)
    start = prior()
    target, gram = full_fit(pool, start)
    record = dict(local=projection(panel.costs(sp.local(panel.x))),
                  full=projection(panel.costs((test@target).round(9))))
    for i in range(16):
        lesson = sample(pool, 12, seed(7201, "contrast", i))
        acts = init(lesson, start)
        valid = sp.Batch(Random(seed(i, "assay")).sample(cases[768:1024], 128))
        trial = expand(valid.x)

        def assay(w):
            return valid.costs((trial@w.T).round(9)).sum(0)

        def loss(w):
            return risk(w, target, gram)

        def measure(name, moves, changed):
            w, _ = fit(lesson, moves, start)
            d = panel.costs((test@w).round(9))
            record.setdefault(name, []).append([*projection(d), changed, int(assay(w)), float(loss(w))])

        measure("original", acts, 0)
        for method, fn in [("panel", assay), ("full_loss", loss)]:
            for use in (False, True):
                moves, changed = correct(lesson, acts, start, use, fn)
                measure(method+("_terminal" if use else "_immediate"), moves, changed)
    print({k: np.mean(v, axis=0).tolist() if isinstance(v[0], list) else v for k, v in record.items()})
    return record


if __name__ == "__main__":
    data = screen()
    with (HERE/"endcourse.json").open("x") as out:
        print(json.dumps(data, sort_keys=True, indent=1, allow_nan=False), file=out)
