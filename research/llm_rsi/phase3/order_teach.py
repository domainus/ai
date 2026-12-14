"""Use a continuation policy to test the same pairs of initial order changes."""

from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from . import factor_lora as lora, order as o, order_model as om, warehouse

ROUNDS = 6
DEPTH = 3
SOURCE = 512
PUPIL = 1024
ARMS = ("live", "uniform", "advance", "prior", "early", "linear")
CTX = np.asarray(om.CONTEXT)
X = np.concatenate([np.eye(r)[c] for r, c in zip(om.SHAPES, CTX.T)], axis=1)
PRIOR = X@np.array([-.71,.71,.30,-.10,-.10,-.10,.31,.16,-.47,-.14,.16,-.02,
                   .33,.14,-.47,.01,-.01,.46,-.46])
FIXED = dict(g0=o.ZERO, advance=CTX[:,0]*3., prior=PRIOR*3.)


def info(panel):
    return dict(jobs=panel.size, draws=panel.draws, tries=panel.backtracks,
                raw=sha256(panel.raw.tobytes()).hexdigest(), tapes=sha256(panel.tapes.tobytes()).hexdigest())


def record(run):
    counts = run.stats.sum((0,1)).tolist()
    return dict(requests=int((run.stats[...,0]>=0).sum()), solved=int(run.hits.sum()),
                lengths=np.bincount(run.stats[...,0].ravel()+1, minlength=DEPTH+2).tolist(),
                rolls=counts[1], pushes=counts[2], choices=counts[3], no=counts[4], contexts=counts[5],
                proof=sha256(run.stats.tobytes()+run.log.tobytes()+run.words.tobytes()).hexdigest())


def lessons(run):
    """A failed attempt loses to any verified schedule. A tie contributes zero."""
    step = run.stats[...,0]
    cost = np.where(step>0, step, DEPTH+1)
    eligible = (step[:,1]>=0) & (cost[:,0]!=cost[:,1])
    rows = run.log[eligible,:,0,2]
    best = cost[eligible,0] < cost[eligible,1]
    return np.where(best[:,None], rows, rows[:,::-1]).copy()


def fit_linear(pairs):
    # Direct small alternative. The fixed L2 penalty matches 9351.
    from scipy.optimize import minimize
    from scipy.special import expit
    diff = X[pairs[:,1]]-X[pairs[:,0]]

    def loss(w):
        scores = diff@w
        value = np.logaddexp(0,scores).sum()+w@w
        return value, diff.T@expit(scores)+2*w

    fit = minimize(loss, np.zeros(X.shape[1]), jac=True)
    if np.max(np.abs(fit.jac)) > 1e-4:
        raise ArithmeticError("linear fit")
    return 3*X@fit.x


class Writer:
    def __init__(self, head, key):
        self.head = head
        self.w = head.init(key)
        self.opt = torch.optim.Adam(self.w, lr=.002)
        self.books = []

    def fit(self, pairs, steps):
        self.books.append(pairs)
        a, b = torch.from_numpy(np.concatenate(self.books).astype(np.int64)).T
        if len(a) == 0:
            raise ValueError("no lessons")
        for _ in range(steps):
            z = self.head(self.w)-self.head.base
            loss = F.softplus(z[b]-z[a]).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        with torch.no_grad():
            result = self.head(self.w)-self.head.base
        return result.double().numpy()*3


class Classroom:
    """Hold questions and panel fixed, vary only the verifier's continuation."""
    def __init__(self, key, size, n, h, strong):
        self.key, self.strong = key, strong
        self.panel = o.mistakes(key, size, n, h)
        self.jobs = warehouse.unpack(self.panel.raw)
        self.checked = [set() for _ in self.jobs]
        self.questions = None

    def ask(self, policy):
        start = perf_counter()
        run = o.run(self.panel, self.key, policy, strong=self.strong, teach=True, depth=DEPTH)
        seconds = perf_counter()-start
        root = run.log[:,:,0]
        if self.questions is not None and not np.array_equal(root, self.questions):
            raise ArithmeticError("different first edits")
        self.questions = root.copy()
        run.verify(self.jobs, self.checked)
        labels = lessons(run)
        report = record(run)
        report.update(seconds=seconds, lessons=len(labels), questions=sha256(root.tobytes()).hexdigest(),
                      pairs=labels.astype("<i2").tobytes().hex(),
                      costs=(run.stats[...,0]+1).astype(np.uint8).tobytes().hex())
        return labels, report


def evolve(head, key, strong):
    writers = {a: Writer(head, key) for a in ARMS if a != "linear"}
    rules = dict.fromkeys(ARMS, o.ZERO)
    history, logs, linear = {"g0":o.ZERO}, [], []
    for g in range(1, ROUNDS+1):
        room = Classroom((key,g), SOURCE, 18, 52, strong)
        teachers = {**rules, "uniform":o.ZERO, "advance":FIXED["advance"], "prior":FIXED["prior"]}
        if g>2:
            teachers["early"] = history["g2"]
        visit = dict(panel=info(room.panel))
        for a in ARMS:
            pairs, report = room.ask(teachers[a])
            start = perf_counter()
            if a == "linear":
                linear.append(pairs)
                rules[a] = fit_linear(np.concatenate(linear))
            else:
                rules[a] = writers[a].fit(pairs, 4)
                report["weights"] = lora.digest(writers[a].w)
            report.update(fit=perf_counter()-start, std=float(rules[a].std()))
            visit[a] = report
        history[f"g{g}"] = rules["live"]
        logs.append(visit)
        print("visit", g, *(visit[a]["lessons"] for a in ARMS))
    return {**history, **{a: rules[a] for a in ARMS if a!="live"}}, logs


def handoff(head, key, teachers, strong):
    room = Classroom(key, PUPIL, 19, 55, strong)
    pupils, log = {}, dict(panel=info(room.panel))
    for name, rule in teachers.items():
        pairs, report = room.ask(rule)
        start = perf_counter()
        new = Writer(head, key)
        pupils[name] = new.fit(pairs, 16)
        report.update(fit=perf_counter()-start, weights=lora.digest(new.w), std=float(pupils[name].std()))
        log[name] = report
        print("reset", name, report["lessons"], report["solved"])
    return pupils, log
