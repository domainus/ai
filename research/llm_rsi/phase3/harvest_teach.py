"""The verifier may group proposed answers. It cannot edit them or score deployment."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, softmax

from . import harvest_plan as dp, transaction_trial as model

t = model.t
B = 128
POOL = 8*B
WIDTH = 4
RIDGE = 25.


def design(basis, ref, x):
    return model.design(basis, (None,)*5, x, ref, "metric")


def objective(w, x, width, bits, eps):
    """Likelihood of one noisy conjunction bit per group. Never impute its failures."""
    z = x @ w
    lp = np.add.reduceat(log_expit(z), width.cumsum()-width)
    mass = np.exp(lp)
    yes = eps + (1-2*eps)*mass
    no = eps + (1-2*eps)*(-np.expm1(lp))
    if eps == 0:
        # An all-positive group can have a joint mass below float64 range.
        loss = -np.where(bits, lp, np.log(no)).sum()
        dz = np.where(bits, -1., mass/no).repeat(width)*expit(-z)
    else:
        prob = np.where(bits, yes, no)
        loss = -np.log(prob).sum()
        dz = ((1-2*eps)*mass*np.where(bits, -1., 1.)/prob).repeat(width)*expit(-z)
    return loss + .5*RIDGE*(w[1:]@w[1:]), x.T@dz + RIDGE*np.r_[0., w[1:]]


def fit(history, eps):
    args = tuple(np.concatenate(x) for x in zip(*history, strict=True))
    out = minimize(objective, np.zeros(args[0].shape[1]), args=(*args, eps), jac=True,
                   method="L-BFGS-B", bounds=[(-8., 8.)]*args[0].shape[1],
                   options={"maxiter":100})
    if not out.success or not np.isfinite(out.fun):
        raise ArithmeticError(out.message)
    return out.x


def summary(scores, label):
    idx = np.arange(len(label)), label
    top = scores[idx]
    other = scores.copy()
    other[idx] = -np.inf
    return np.stack([top, scores.mean(1), scores.std(1), top-other.max(1),
                     (scores > top[:, None]).mean(1), softmax(scores*24, axis=1)[idx]], 1)


@dataclass(frozen=True)
class Offers:
    moved: bool
    label: np.ndarray
    features: np.ndarray
    top: np.ndarray
    pupil: np.ndarray

    def choose(self, writer, arm):
        p = self.top
        f = self.features
        if arm == "hedge" or arm == "hedge2":
            if self.moved:
                p = expit(.8*(2*f[:, 4]+f[:, 6]-f[:, 12]-f[:, 10])+.5)
        elif writer is not None:
            p = expit(f @ writer)
        if arm not in ("yield", "max"):
            p = p*(1.-self.pupil)**.25
        return p


def propose(basis, w, ref, x):
    data = design(basis, ref, x)
    scores = t.rule.predict(data, w)
    label = scores.argmax(1)
    base = data[-1]
    raw = (basis.x[x,None,:]*basis.x[ref]).sum(2)
    f = np.concatenate([summary(z, label) for z in (scores, base, scores-base, raw)], 1)
    f = (f-f.mean(0))/np.maximum(1.e-5, f.std(0))
    f = np.column_stack([np.ones(len(x)), np.clip(f, -3., 3.)])
    pick = np.arange(len(x)), label
    return Offers(bool(np.any(w)), label, f, softmax(24.*scores.astype(float), axis=1)[pick],
                  softmax(12.*scores.astype(float), axis=1)[pick])


def schedule(offers, writer, arm, eps):
    p = offers.choose(writer, arm)
    if arm in ("hedge2", "pair", "learn2", "single", "triple"):
        m = {"single":1, "triple":3}.get(arm, 2)
        return np.argsort(-p, kind="stable")[:m*B], np.full(B, m)
    rows, size, _ = dp.plan(p, B, eps, WIDTH, robust=arm=="robust")
    return rows, size


def ask(panel, ids, labels, sizes, eps):
    """Only the agreed SQL answers cross into either learner."""
    _, _, y, coins = panel
    passed = np.logical_and.reduceat(labels == y[ids], sizes.cumsum()-sizes)
    return passed ^ (coins[:B, 0] < eps)


def collect(basis, panel, offers, writer, arm, eps):
    ref, x, _, _ = panel
    ids, sizes = schedule(offers, writer, arm, eps)
    labels = offers.label[ids]
    bits = ask(panel, ids, labels, sizes, eps)
    keep = bits.repeat(sizes)
    sel = ids[keep]
    obs = t.likelihood(t.BINARY[None], t.BINARY[:, labels[keep]].T, 0.)
    lesson = design(basis, ref[sel], x[sel]), obs
    history = offers.features[ids], sizes, bits
    trace = dict(ids=ids.tolist(), sizes=sizes.tolist(), proposals=labels.tolist(),
                 answers=bits.astype(int).tolist(), slate=t.digest(offers.label))
    return lesson, history, trace


def full(basis, panel, eps, budget):
    ref, x, y, coins = (part[:budget//4] for part in panel)
    replies = t.binary(y, coins, eps)
    data = design(basis, ref, x)
    return (data, t.likelihood(t.BINARY[None], replies, eps)), dict(
        book=(replies@(1 << np.arange(4))).tolist())


def step(w, history, lesson):
    if len(lesson[1]) == 0 and not any(len(x[1]) for x in history):
        return w.copy()
    return t.improve(w, [*history, lesson])


def train(basis, panels, arm, eps):
    start = perf_counter()
    path, writers = [t.initial()], [None]
    history, memory, log, swaps = [], [], [], {}
    for g, panel in enumerate(panels, 1):
        w = path[-1]
        writer = writers[-1]
        if arm in ("all", "extra"):
            lesson, trace = full(basis, panel, eps, B*(WIDTH if arm=="extra" else 1))
        else:
            source = path[0] if arm == "fixed" else w
            offers = propose(basis, source, *panel[:2])
            lesson, batch, trace = collect(basis, panel, offers, writer, arm, eps)
            history.append(batch)
            if arm in ("live", "yield", "robust", "learn2") or (arm=="first" and g==1):
                writer = fit(history, eps)
            if arm == "live" and g in t.FORK:
                for name, index in (("zero",0), ("one",1), ("lag",g-2)):
                    if name == "lag" and index == 1:
                        continue
                    repl, _, details = collect(basis, panel, offers, writers[index], arm, eps)
                    swaps[name+str(g)] = step(w, memory, repl)
                    trace[name] = details
        nxt = step(w, memory, lesson)
        path.append(nxt)
        memory.append(lesson)
        writers.append(writer)
        trace.update(checkpoint=t.digest(nxt),
                     verifier=writer.tolist() if writer is not None else None)
        log.append(trace)
    return path, writers, swaps, dict(log=log, seconds=perf_counter()-start)
