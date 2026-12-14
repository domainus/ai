"""One public six-visit test and fresh learner transfer under a shared test budget."""

from dataclasses import dataclass
import json
from time import perf_counter

import numpy as np

from . import probe_menu as menu, probe_rules as rules, probe_trace as tr
from .domain import seed

TRAIN, RESET, CHECK = 9191, 9192, 9193
G = tuple(f"g{i}" for i in range(7))
FORK = (3, 5, 6)
CONTROL = ("uniform", "early", "paired", "short", "entropy", "median", "random", "raw")
RESETS = 4


@dataclass
class Queue:
    trace: tr.Traces
    replies: tr.Replies

    def ask(self, i, k):
        # The first k positions are safe iff the state just after their last move is tight.
        return (self.replies.first[i] >= k,
                self.replies.work[self.trace.start[i]+k-1])

    def audit(self, r):
        lo, hi = r.interval
        e = self.replies.first
        if not ((lo <= e) & (e <= hi)).all() or r.calls != r.per_case.sum():
            raise ArithmeticError("unsound probe interval or meter")

    def probe(self, f, weights, method="full", all_cases=False):
        z = f.apply(self.trace, len(weights) == 53) @ weights
        rng = np.random.default_rng(seed(self.replies.stats["key"], "rotate"))
        b = len(z) if all_cases else int((self.trace.size > 1).sum())
        r = rules.probe(self.trace, z, self.ask, method, b, rng)
        self.audit(r)
        if all_cases and (r.interval[0] != r.interval[1]).any():
            raise ArithmeticError("unfinished full search")
        return r


def source(f, data, mode):
    plain = mode == "raw"
    zero = np.zeros(f.apply(data[0].trace, plain).shape[1])
    state = [rules.Codes(zero, 3*tr.OPTIONS, 0)]
    output = {0: state[0]}
    rows, log = [], []
    method = "full" if mode in ("live", "raw", "early", "uniform", "ceiling") else mode
    clock = perf_counter()
    for g, q in enumerate(data, 1):
        k = 0 if mode == "uniform" else min(1, g-1) if mode == "early" else g-1
        view = q.probe(f, state[k].scores, method, mode == "ceiling")
        if mode == "live" and g in FORK:
            for name, a in (("zero", 0), ("lag", g-2)):
                replacement = q.probe(f, state[a].scores)
                output[f"{name}{g}"] = rules.learn(f, rows+[(q.trace, replacement)])
        rows.append((q.trace, view))
        model = rules.learn(f, rows, plain)
        state.append(model)
        output[g] = model
        log.append(dict(**view.summary(), gradient=model.residual))
    return output, dict(visits=log, seconds=perf_counter()-clock)


def build():
    data = [Queue(*tr.prepare(seed(TRAIN, i), 8, 30, 256)) for i in range(6)]
    f = rules.Features(data[0].trace, menu.programs(json.loads(menu.OUT.read_bytes())))
    configs = {}
    teachers = {}
    for name in ("live", *CONTROL, "ceiling"):
        w, configs[name] = source(f, data, name)
        if name == "live":
            teachers.update({f"g{k}" if isinstance(k, int) else k: v for k, v in w.items()})
        else:
            teachers[name] = w[6]
    return f, teachers, dict(queues=[q.replies.stats for q in data], methods=configs)


def transfer(f, teachers):
    exam = Queue(*tr.prepare(CHECK, 9, 32, 1536))
    schools = [Queue(*tr.prepare(seed(RESET, i), 8, 32, 448)) for i in range(RESETS)]
    metrics, actors = {}, {}
    for name, head in teachers.items():
        teaching = []
        actors[name] = []
        for q in schools:
            fees = q.probe(f, head.scores, all_cases=True)
            view = q.probe(f, head.scores)
            child = rules.learn(f, [(q.trace, view)])
            out = exam.probe(f, child.scores, all_cases=True)
            actors[name].append(child.solver)
            teaching.append(dict(full=fees.summary(), paid=view.summary(), next=out.summary(),
                                 gradient=child.residual))
        metrics[name] = teaching
    # Two passive resets and an unlimited proof diagnostic. No source labels or teacher.
    for name, kind in (("rotate", "paired"), ("half", "median"), ("truth", "paired")):
        actors[name] = []
        metrics[name] = []
        for q in schools:
            view = q.probe(f, teachers["g0"].scores, kind, name == "truth")
            child = rules.learn(f, [(q.trace, view)])
            out = exam.probe(f, child.scores, all_cases=True)
            actors[name].append(child.solver)
            metrics[name].append(dict(paid=view.summary(), next=out.summary(), gradient=child.residual))
    for k in ("g6", *CONTROL, "ceiling"):
        actors["direct_"+k] = [teachers[k].solver]
    return actors, dict(queues=[q.replies.stats for q in schools], exam=exam.replies.stats, rows=metrics)
