"""Fit an added check from the SQL outcomes elicited by the previous program."""

import numpy as np
from scipy.special import expit

from . import cascade as c

s,q = c.s,c.s.q
STEPS, WIDTH = 6,96
CURRICULA = ("live","fixed","random","confident")
PRIOR = 3.


def fit(x,y):
    """Predict replies, including flips. L2 penalty also applies to the intercept."""
    w = np.zeros(x.shape[1])
    for _ in range(50):
        p = expit(x@w)
        g = x.T@(y-p)-PRIOR*w
        if np.linalg.norm(g)<1.e-7:
            return w
        h = (x.T*(p*(1-p)))@x+PRIOR*np.eye(len(w))
        d = np.linalg.solve(h,g)
        # Backtrack in case all queried edges have almost the same answer.
        def loss(v):
            return np.logaddexp(0.,(1.-2.*y)*(x@v)).sum()+.5*PRIOR*(v@v)
        ceiling = loss(w)
        for _ in range(32):
            if loss(w+d)<=ceiling+1.e-11:
                break
            d *= .5
        else:
            raise ArithmeticError("failed line search")
        w += d
    raise ArithmeticError("unconverged checker")


def fresh(m,z,arm,last,key,fold,g):
    rng = np.random.default_rng(s.task.seed("cascade-ask",key,fold,g))
    score = {"live":-abs(z-1.5),"fixed":-abs(m.start-1.5),
             "random":np.zeros_like(z),"confident":z}[arm]
    rank = score+.75*rng.gumbel(size=len(z))
    rank[last] = -np.inf
    if np.isfinite(rank).sum()<WIDTH:
        raise ValueError("too few new questions")
    return np.argsort(-rank,kind="stable")[:WIDTH]


def source(rooms,arm,key,eps):
    """Only the Oracle call and end-of-fit audit receive role codes."""
    state = [m.start for m,_ in rooms]
    indices = [[] for _ in rooms]
    answers = [[] for _ in rooms]
    programs = []
    errors = []
    for g in range(STEPS):
        views = []
        for j,(m,y) in enumerate(rooms):
            views.append(c.inspect(m,state[j]))
            picks = fresh(m,state[j],arm,indices[j],key,j,g)
            rng = np.random.default_rng(s.task.seed("cascade-flip",key,j,g))
            yes = s.collide(y,m.left[picks],m.right[picks]) ^ (rng.random(WIDTH)<eps)
            answers[j].extend(yes)
            indices[j].extend(picks)
        x = np.vstack([v[ii] for v,ii in zip(views,indices,strict=True)])
        y = np.concatenate(answers)
        w = fit(x,y)
        programs.append(w)
        state = [v@w for v in views]
        errors.append(float(np.mean((expit(x@w)-y)**2)))
    rows = []
    for (m,y),ii,yes in zip(rooms,indices,answers,strict=True):
        ok = s.collide(y,m.left[ii],m.right[ii])
        rows.append(dict(indices=np.asarray(ii).tolist(),truth=q.pack(ok),bits=q.pack(yes)))
    return programs,dict(books=rows,brier=errors,weights=np.asarray(programs).tolist())


def offline(rooms,rows):
    """All replies available on the first step. No new questions."""
    books = [(row["indices"],np.unpackbits(np.frombuffer(bytes.fromhex(row["bits"]),np.uint8),
                                           bitorder="little").astype(bool)) for row in rows]
    state = [m.start for m,_ in rooms]
    program = []
    for _ in range(STEPS):
        views = [c.inspect(m,z) for (m,_),z in zip(rooms,state,strict=True)]
        w = fit(np.vstack([v[ii] for v,(ii,_) in zip(views,books,strict=True)]),
                np.concatenate([y for _,y in books]))
        program.append(w)
        state = [v@w for v in views]
    return program


def train(rooms,key,eps):
    code,log = {},{}
    for name in CURRICULA:
        code[name],log[name] = source(rooms,name,key,eps)
    live = code.pop("live")
    for i in range(STEPS+1):
        code[f"g{i}"] = live[:i]
    for i in (1,2,4):
        code[f"freeze{i}"] = live[:i]+[live[i-1]]*(STEPS-i)
    for name in ("fixed","random","live"):
        full = offline(rooms,log[name]["books"])
        code["batch_"+name] = full
        if name!="live":
            code["once_"+name] = full[:1]
            code["repeat_"+name] = full[:1]*STEPS
    return code,log
