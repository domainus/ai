"""39. Shared SQL equivalence exercise and retained Qwen descriptor metric."""

from hashlib import sha256
import sqlite3

import numpy as np

from . import carry_trial as q

r = q.r
task = r.task
ROUNDS = 6
BATCH = 256
EPS = {"strong":0., "blind":.04}


def checksum(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def exercise(folds, key):
    """Return public opaque descriptor IDs and the practice checker's private labels."""
    roles = task.split()[list(folds)].ravel()
    raw = (roles[:,None]*task.enc.ALIASES + np.arange(task.enc.ALIASES)).ravel()
    np.random.default_rng(task.seed("exercise",key)).shuffle(raw)
    return task.storage()[raw], raw//task.enc.ALIASES


def collide(role, left, right):
    if np.any(left == right):
        raise ValueError("self insertion")
    return role[left] == role[right]


def sql_check(role, left, right):
    """Literal two-row version of the fast public collision bit."""
    db = sqlite3.connect(":memory:")
    try:
        db.execute("create table pair (code int, role int, unique(code,role))")
        for i,(x,y) in enumerate(zip(left,right,strict=True)):
            db.execute("insert into pair values(?,?)",(i,int(role[x])))
            got = db.execute("insert or ignore into pair values(?,?)",(i,int(role[y])))
            if (got.rowcount == 0) != bool(collide(role,x,y)):
                raise AssertionError("SQL disagreement")
    finally:
        db.close()


def train(x, left, right, ridge=.15):
    """Retain all approved pairs. Empty books default to the identity."""
    d = x.shape[1]
    if not len(left):
        return np.eye(d)
    a, b = x[left], x[right]
    scale = d/(2*len(left))
    precision = np.linalg.inv(scale*((a-b).T@(a-b)) + ridge*np.eye(d))
    # An overall positive constant cancels under the Frobenius normalization.
    p = precision @ (a.T@b + b.T@a) @ precision
    norm = np.linalg.norm(p)
    if not np.isfinite(norm) or not norm > 0:
        raise ArithmeticError("empty signal")
    return np.sqrt(d)*p/norm


def head(x, p, left):
    a = x@p
    w = np.maximum(.1,(a*x).sum(1))**-.5
    return (w[left,None]*a[left])@(w[:,None]*x).T


def deploy(v, heads, key, extra=False):
    """Metrics are evaluated only after the last training visit, on public fold seven."""
    reports = {name:[] for name in heads}
    if extra:
        reports["extra"] = []
    for n in q.RUNGS:
        data, truth = r.school(key,[7],n,q.VENDORS)
        scales = tuple(map(q.d.norm,r.scores(np.eye(v.shape[1]),data,v)))
        rng = np.random.default_rng(task.seed("cross-tries",key,n))
        noise = rng.gumbel(scale=.01,size=(2,q.VENDORS,q.SAMPLES*4,n,n))
        for name in reports:
            w = heads["g0" if name=="extra" else name]
            scores = r.scores(w,data,v) if w.ndim==2 else q.ladder(v,w,data)
            reports[name].append(q.outcomes(scores,truth,scales,noise,name=="extra"))
    return {name:q.summarize(rows) for name,rows in reports.items()}
