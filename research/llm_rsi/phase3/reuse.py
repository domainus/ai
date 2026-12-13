"""Shared decision rule for revising solver training and revising itself."""
from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import scale as z
from .domain import HERE, seed
from .offspring import start
from .patches import Author

KEYS = (8402,8403,8404)
OUT = HERE/f"reuse-{KEYS[0]}.json"
FIRST = (0,3,7)
# Action identifiers are grid indices, ordered by tie priority.
OPTIONS = np.array([5,1,2,4,6])
N = 32
CUES = "ABCDEFGLMNPQRSTUWXYZ"
RAW = "ABCDEF"
ASK = """Design a decision rule for picking the last experiment in a small search. For each problem we have measured a baseline and changes of size one and four on the same panel of cases. Let u and v be mean gains from one and four. A common scale normalizes all magnitudes.
Choose 5 useful interaction terms to predict how valuable each intermediate experiment will be. They will be multiplied by learned coefficients. Each term is a product of two statistics.
A u, B v, C v-u, D abs(u), E abs(v), F abs(v-u), G v minus 4u.
L deviation of unit gains, M deviation of large gains, N deviation of their difference, P correlation of gains.
Q fraction unit helps, R fraction large helps, S fraction large beats unit, T frequency both lose, U frequency the two disagree in sign.
W unit has best mean, X large has best mean, Y both means negative, Z constant one.
Use two letters per product and five products then |."""


class Writer(Author):
    grammar = (CUES,)*10+("|",)
    distinct = ()


def facts(samples):
    """Scale invariant summaries. Shape (..., number of cases, 3)."""
    base,small,big = np.moveaxis(samples,-1,0)
    a,b = small-base,big-base
    def avg(x):
        return x.mean(-1)
    def sd(x):
        return x.std(-1)
    scale = np.sqrt(avg(a*a+b*b))
    scale = np.where(scale==0,1.,scale)
    a,b = a/scale[...,None],b/scale[...,None]
    u,v = avg(a),avg(b)
    denom = sd(a)*sd(b)
    cor = np.divide(avg(a*b)-u*v,denom,out=np.zeros_like(u),where=denom>1e-12)
    values = [u,v,v-u,abs(u),abs(v),abs(v-u),v-4*u,sd(a),sd(b),sd(b-a),cor,
              avg(a>0),avg(b>0),avg(b>a),avg((a<0)&(b<0)),avg(a*b<0),
              (u>=v)&(u>0),(v>u)&(v>0),(u<0)&(v<0),np.ones_like(u)]
    return dict(zip(CUES,values,strict=True))


def basis(samples,terms):
    f = facts(samples)
    cols = [f["Z"]]+[f[a]*f[b] for a,b in terms]
    x = np.stack(cols,-1)
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def best(values,candidates):
    """First argmax in sorted trial order, including zero."""
    choices = np.broadcast_to(np.asarray(candidates),values.shape[:-1]+(len(candidates),))
    scores = np.take_along_axis(values,choices,-1)
    return np.min(np.where(scores==scores.max(-1,keepdims=True),choices,99),-1)


def observe(scout,third):
    choices = np.column_stack([np.tile(FIRST,(len(third),1)),OPTIONS[third]])
    scores = np.take_along_axis(scout,choices,1)
    return np.min(np.where(scores==scores.max(1,keepdims=True),choices,99),1)


def features(data,terms):
    return basis(data["scout"][...,FIRST],terms)


def payoff(data,mode):
    marks = data["scout"].mean(1)
    picks = np.stack([best(marks,(*FIRST,int(k))) for k in OPTIONS],-1)
    score = {"strong":data["strong"],"blind":data["jury"].mean(1)}[mode]
    return np.take_along_axis(score,picks,1)


def labels(values):
    spread = np.ptp(values,axis=1,keepdims=True)
    return (values-values.mean(1,keepdims=True))/np.where(spread==0,1,spread)


def propose(x,w):
    return (x@w).argmax(-1)


@dataclass(frozen=True)
class Task:
    x: np.ndarray
    value: np.ndarray
    terms: tuple


def advance(task,fit,dev,w,teacher):
    x = task.x[fit]
    y = labels(task.value[fit])
    delta = x.T@(y-x@w)/len(fit)
    def trial(k):
        guess = propose(task.x[dev],w+z.GRID[k]*delta)
        return task.value[dev,guess]

    survey = np.stack([trial(k) for k in FIRST],axis=1)
    if type(teacher) is int:
        extra = teacher
    else:
        extra = int(OPTIONS[propose(basis(survey,task.terms),teacher)])
    checks = np.column_stack([survey,trial(extra)])
    scales = np.array([*FIRST,extra])
    avg = checks.mean(0)
    chosen = int(min(scales[avg==avg.max()]))
    next_w = w+z.GRID[chosen]*delta
    return dict(w=next_w.tolist(),extra=extra,chosen=chosen,scores=avg.tolist())


def order(key):
    return np.random.default_rng(seed("reuse",key)).permutation(384).reshape(6,2,N)


def run(task,key):
    zero = np.zeros((task.x.shape[1],len(OPTIONS)))
    arms = ("Live","Frozen","First","Wide")
    weights = dict.fromkeys(arms,zero)
    rows,early = [],zero
    for j,(i,d) in enumerate(order(key)):
        row = {}
        how = dict(Live=weights["Live"],Frozen=zero,First=early,Wide=6,
                   Fork0=zero,Fork1=early)
        for name,teacher in how.items():
            w = weights.get(name,weights["Live"])
            row[name] = advance(task,i,d,w,teacher)
        rows.append(row)
        weights = {k:np.array(row[k]["w"]) for k in arms}
        if j==0:
            early = weights["Live"]
    return rows


def crossed(task,key,own,next_order):
    zero = np.zeros((task.x.shape[1],len(OPTIONS)))
    live = peer = history = zero
    for row,ref,(i,d) in zip(own,next_order,order(key),strict=True):
        row["Swap"] = advance(task,i,d,live,peer)
        row["Cross"] = advance(task,i,d,history,peer)
        history = np.array(row["Cross"]["w"])
        live,peer = np.array(row["Live"]["w"]),np.array(ref["Live"]["w"])


def train(data,mode,terms):
    job = Task(features(data,terms),payoff(data,mode),terms)
    rows = [run(job,k) for k in KEYS]
    for n,key in enumerate(KEYS):
        crossed(job,key,rows[n],rows[(n+1)%len(rows)])
    x = job.x
    ridge = np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@labels(job.value))
    return dict(history=rows,ridge=ridge.tolist())


def main():
    tick = perf_counter()
    info = start(["REUSE.md"])
    raw = z.OUT.read_bytes()
    data = z.decode(json.loads(raw)["data"])
    engine = Writer()
    _,trace = engine.draw(KEYS[0],"reuse",ASK)
    terms = [row[i:i+2] for row in trace["raw"] for i in range(0,10,2)]
    output = {}
    for name,b in (("qwen",terms),("raw",[k+"Z" for k in RAW])):
        groups = {}
        for mode in ("strong","blind"):
            groups[mode] = train(data,mode,b)
            print(name,mode,[[row["Live"]["extra"] for row in history]
                            for history in groups[mode]["history"]],flush=True)
        output[name] = dict(terms=b,**groups)
    record = dict(keys=KEYS,weights=info,lock=sha256(raw).hexdigest(),trace=trace,
                  setup=engine.setup,results=output,seconds=perf_counter()-tick)
    with OUT.open("x") as dst:
        print(json.dumps(record,separators=(",",":"),allow_nan=False),file=dst)


if __name__=="__main__":
    main()
