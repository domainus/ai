"""A locator writes a binary search tree. The recipient only observes proof intervals."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from . import pooled
from .probe_trace import OPTIONS, Traces


@dataclass
class Codes:
    scores: np.ndarray
    solver: np.ndarray
    residual: float


class Features:
    """One public, label-free scale, frozen before the first probe."""

    def __init__(self, trace, terms):
        a = np.column_stack([trace.path, trace.local])
        self.mean = a.mean(0)
        self.sd = a.std(0).clip(.05)
        self.programs = terms

    def apply(self, trace, plain=False):
        a = (np.column_stack([trace.path, trace.local])-self.mean)/self.sd
        if plain:
            return a
        return np.column_stack([a, np.tanh(a @ self.programs.T)])


def distribution(z, trace):
    m = np.maximum.reduceat(z, trace.start)
    e = np.exp(z-m[trace.row])
    return e/np.add.reduceat(e, trace.start)[trace.row]


def loss(z, trace, lo, hi):
    """Conditional likelihood of the actual answer interval, including censored ones."""
    match = (trace.pos >= lo[trace.row]) & (trace.pos <= hi[trace.row])
    known = np.where(match, z, -np.inf)

    def normal(s):
        m = np.maximum.reduceat(s, trace.start)
        e = np.exp(s-m[trace.row])
        den = np.add.reduceat(e, trace.start)
        return m+np.log(den), e/den[trace.row]

    full, p = normal(z)
    seen, a = normal(known)
    return (full-seen).sum(), p-a


def fit(trace, a, lo, hi, ridge=4):
    if not ((lo <= hi) & (lo >= 0) & (hi < trace.size)).all():
        raise ValueError("empty label interval")

    def objective(w):
        l, v = loss(a @ w, trace, lo, hi)
        return l+ridge*(w @ w)/2, a.T @ v+ridge*w

    r = minimize(objective, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B",
                 options={"ftol": 1.e-10, "maxiter": 200})
    if not r.success or not np.isfinite(r.x).all():
        raise ArithmeticError(r.message)
    return r.x, float(abs(r.jac).max())


def learn(f, rows, plain=False):
    trace = Traces(*(np.concatenate([getattr(t, name) for t, _ in rows])
                     for name in ("size", "path", "local")))
    lo, hi = np.concatenate([r.interval for _, r in rows], axis=1)
    scores, a = fit(trace, f.apply(trace, plain), lo, hi)
    local = (trace.local-f.mean[-32:])/f.sd[-32:]
    risk, b = fit(trace, local, lo, hi)
    return Codes(scores, 3*OPTIONS-3*risk/f.sd[-32:], max(a, b))


@dataclass
class Lessons:
    interval: np.ndarray
    calls: int
    nodes: int
    per_case: np.ndarray

    def summary(self):
        lo, hi = self.interval
        return dict(calls=self.calls, nodes=self.nodes, cases=len(lo),
                    exact=int((lo == hi).sum()), tested=int((self.per_case > 0).sum()),
                    span=float((hi-lo+1).mean()))


def probe(trace, z, ask, method, budget, rng):
    """Pay per answered binary test. The same queue is available to all methods."""
    n = len(trace.size)
    lo, hi = np.zeros(n, int), trace.size.copy()-1
    count = np.zeros(n, int)
    calls = nodes = 0

    def test(i, k):
        nonlocal calls, nodes
        if not lo[i] < k <= hi[i] or calls >= budget:
            raise ArithmeticError("invalid probe")
        right, work = ask(i, k)
        calls += 1
        nodes += int(work)
        count[i] += 1
        if right:
            lo[i] = k
        else:
            hi[i] = k-1

    if method in ("median", "random", "entropy", "last"):
        p = distribution(z, trace)
        for i, (j, s) in enumerate(zip(trace.start, trace.size)):
            if s == 1 or calls == budget:
                continue
            if method == "entropy":
                k = 1+abs(p[j:j+s-1].cumsum()-.5).argmin()
            elif method == "random":
                k = rng.integers(1, s)
            elif method == "last":
                k = s-1
            else:
                k = s//2
            test(i, k)
    elif method in ("full", "short", "paired"):
        codes = trees(trace, z, rng if method == "paired" else None)
        order = np.argsort(trace.size, kind="stable") if method == "short" else range(n)
        for i in order:
            while lo[i] < hi[i] and calls < budget:
                test(i, codes[i][lo[i], hi[i]+1])
    else:
        raise ValueError(method)
    return Lessons(np.stack([lo, hi]), calls, nodes, count)


def trees(trace, z, rng=None):
    """Compile ordered trees. Randomized worst-case code if a generator is supplied."""
    if rng is not None:
        return [pooled.tree(pooled.paired(int(s), rng.integers(max(1, s//2)))) for s in trace.size]
    p = distribution(z, trace)
    codes = [None]*len(trace.size)
    for s in np.unique(trace.size):
        rows = np.flatnonzero(trace.size == s)
        _, choices = pooled.optimal(p[trace.start[rows, None]+np.arange(s)])
        for i, rule in zip(rows, choices):
            codes[i] = rule
    return codes
