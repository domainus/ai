"""Sample proof trajectories and fit a conditional proposal on successful words."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from . import suffix as p, xor as x
from .domain import seed


@dataclass
class Proposal:
    base: np.ndarray
    extra: np.ndarray
    bank: np.ndarray | None

    def scores(self, c):
        return c @ self.base + p.cues(c, self.bank) @ self.extra

    @classmethod
    def start(cls, base, bank):
        return cls(base, np.zeros(len(base)+(0 if bank is None else len(bank))), bank)


@dataclass
class Batch:
    cues: np.ndarray
    first: np.ndarray
    choice: np.ndarray
    case: np.ndarray
    time: np.ndarray
    diff: np.ndarray
    trials: p.Trials

    def ratios(self, reference=None):
        """Return log q/p on each path, also when collected by another rule."""
        if reference is None:
            return np.bincount(self.case, -self.diff, minlength=len(self.trials.hit))
        q, target = reference
        def lp(score):
            return score[self.choice] - np.logaddexp.reduceat(score, self.first)
        delta = lp(q.scores(self.cues)) - lp(self.cues @ target)
        return np.bincount(self.case, delta, minlength=len(self.trials.hit))


def rollout(a, h, target, agent, key, proposal):
    """One attempt per given root. All trials finish or exhaust their available drops."""
    rows = x.matrices(a).copy()
    b, n = rows.shape
    if proposal.shape != (b,) or proposal.dtype != bool:
        raise ValueError('proposal mask')
    if not (x.inspect(rows)[0] == h).all() or not 1 <= h <= n*(n-1):
        raise ValueError("depth")
    rng = np.random.default_rng(seed("sampler", key))
    live = np.arange(b)
    trace = np.full((b, h), -1, np.int32)
    states = actions = 0
    parts = []
    for t in range(h):
        if not len(rows):
            break
        _, status, menu = x.inspect(rows, True)
        states += len(rows)
        ok = status == 1
        active = ok.any(1)
        if not active.any():
            live = live[:0]
            break
        c = menu[ok]
        score = np.full(ok.shape, -np.inf)
        chosen = np.full_like(score, -np.inf)
        score[ok] = c @ target
        chosen[ok] = agent.scores(c)
        if not np.isfinite(chosen[ok]).all():
            raise ArithmeticError("proposal logits")
        k = np.flatnonzero(active)
        draw = np.where(proposal[live, None], chosen, score)
        drop = (draw + rng.gumbel(size=(b, 4*n))[live])[k].argmax(1)
        live = live[k]
        rows = rows[k]
        trace[live, t] = drop
        delta = (score[k, drop]-np.logaddexp.reduce(score[k], axis=1)
                 -chosen[k, drop]+np.logaddexp.reduce(chosen[k], axis=1))
        sizes = ok.sum(1)[k]
        first = actions + sizes.cumsum()-sizes
        chosen_id = first + ok[k].cumsum(1)[np.arange(len(k)), drop]-1
        parts.append((c, first, chosen_id, live, np.full_like(live, t), delta))
        actions += len(c)
        x.step(rows, drop)
    if len(live) and not (rows==x.identity(n)).all():
        raise ArithmeticError("invalid terminal")
    hit = np.zeros(b, bool)
    hit[live] = True
    trials = p.Trials(hit, trace, states, actions)
    p.verify(a, trials)
    if not parts:
        raise ValueError("no actionable start")
    return Batch(*(np.concatenate(column) for column in zip(*parts)), trials)


def fit(data, old, log_weight, step=.5, ridge=.002):
    """Project weighted choices into a shared log-linear model by conditional MLE."""
    use = data.trials.hit[data.case]
    if not use.any():
        raise ValueError("no successes")
    weight = log_weight[data.case[use]]
    weight = np.exp(weight - np.logaddexp.reduce(weight))
    sizes = np.diff(np.r_[data.first, len(data.cues)])[use]
    first = sizes.cumsum()-sizes
    pick = first + (data.choice-data.first)[use]
    context = np.repeat(np.arange(len(first)), sizes)
    c = data.cues[np.repeat(use, np.diff(np.r_[data.first, len(data.cues)]))]
    design = p.cues(c, old.bank).copy()
    mu = np.add.reduceat(design, first) / sizes[:, None]
    design -= mu[context]
    scale = np.sqrt(np.mean(design**2, axis=0) + .02**2)
    design /= scale
    offset = old.scores(c)

    def objective(w):
        score = offset + design @ w
        z = np.maximum.reduceat(score, first)
        f = np.exp(score-z[context])
        den = np.add.reduceat(f, first)
        loss = weight @ (np.log(den) + z - score[pick])
        delta = (weight/den)[context]*f
        delta[pick] -= weight
        return loss + .5*ridge*(w@w), delta @ design + ridge*w

    res = minimize(objective, np.zeros_like(old.extra), method="L-BFGS-B", jac=True,
                   options={"maxiter":40, "gtol":1e-5})
    if not np.isfinite(res.fun) or not np.isfinite(res.x).all():
        raise ArithmeticError("fit")
    return Proposal(old.base, old.extra + step*res.x/scale, old.bank), dict(
        iterations=int(res.nit), loss=float(res.fun), gradient=float(np.max(np.abs(res.jac))),
        actions=len(c), decisions=len(weight), effective=float(1/(weight@weight)))

def feedback(log_ratio, source):
    """Log of the full-path MLE weight. Source is the actual data-collection law."""
    z = np.logaddexp(log_ratio, 0.) - np.log(2.)
    if source == "mixed":
        return log_ratio - 3*z
    if source == "passive":
        return log_ratio - 2*z
    if source == "active":
        return -2*z
    if source == "pupil":
        return -z
    raise ValueError("source")
