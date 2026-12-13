"""Calibration experiments. The public route planner sees the network and its past receipts."""
from dataclasses import dataclass

import numpy as np

from .domain import seed
from . import network as net

GOALS, NODES, EDGES, QUERIES = 6, 18, 44, 10


@dataclass(frozen=True)
class Graphs:
    endpoints: np.ndarray
    kind: np.ndarray
    nodes: int = NODES
    goals: int = GOALS

    def __post_init__(self):
        n,e = self.kind.shape
        if (self.endpoints.shape!=(n,e,2) or self.goals<1 or self.goals>=self.nodes
                or self.kind.dtype.kind not in "iu" or self.endpoints.dtype.kind not in "iu"
                or (self.kind<0).any() or (self.kind>=len(net.DENSITY)).any()
                or (self.endpoints<0).any() or (self.endpoints>=self.nodes).any()
                or not (self.endpoints[...,0]<self.endpoints[...,1]).all()):
            raise ValueError("calibration graph")


def graph(key,n,nodes=NODES,edges=EDGES,goals=GOALS):
    rng = np.random.default_rng(seed("calibration-graph",key))
    # Draw without replacement. Isolated vertices are allowed.
    pairs = np.stack(np.triu_indices(nodes,1),-1).astype(np.int16)
    if edges>len(pairs):
        raise ValueError("too many edges")
    draw = np.argsort(rng.random((n,len(pairs))),axis=-1)[:,:edges]
    kind = rng.integers(len(net.DENSITY),size=(n,edges),dtype=np.int16)
    return Graphs(pairs[draw],kind,nodes,goals)


def fixtures(key,batch):
    """Draw independent random words, fixing node 0 as a public reference."""
    rng = np.random.default_rng(seed("calibration-words",key))
    n,e = batch.kind.shape
    words = rng.integers(net.OPTIONS,size=(n,batch.nodes,net.SITES),dtype=np.int16)
    words[:,0] = 0
    noise,cost = net.receipts(key,batch.kind.ravel())
    a,b = batch.endpoints.transpose(2,0,1)
    ix = np.arange(n)[:,None]
    relation = words[ix,a]^words[ix,b]
    noise = noise.reshape(n,e,-1)
    observed = np.where(noise<0,-1,relation^noise)
    return words,observed,cost.reshape(n,e)


def summary(key=8101,count=1024):
    kinds = np.repeat(np.arange(len(net.DENSITY)),count)
    error,work = net.receipts(key,kinds)
    table = []
    for i,density in enumerate(net.DENSITY):
        group = error[kinds==i]
        keep = (group>=0).all(-1)
        sign = net.signs(group[keep]).mean()
        table.append(dict(density=float(density),n=count,valid=int(keep.sum()),
                          exact=int((group==0).all(-1).sum()),sign=float(sign),
                          attempts=int(work[kinds==i].sum())))
    return table


def calibration(table):
    p = np.array([x["valid"]/x["n"] for x in table])
    r = np.array([x["sign"] for x in table]).clip(0,1)
    return p,r


def next_edge(pairs, kind, known, confidence, tried, left, rate, fidelity, goals, method):
    """Replan after each observation. Propagate only outward from calibrated nodes."""
    live = {}
    adj = [[] for _ in known]
    for j,(a,b) in enumerate(pairs):
        if tried[j] or (known[a] and known[b]):
            continue
        if known[b]:
            a,b = b,a
        s = rate[kind[j]]
        q = s*fidelity[kind[j]]
        if known[a]:
            live[j] = (b,confidence[a]*q,s)
        else:
            adj[a].append((b,q))
            adj[b].append((a,q))
    if not live:
        return -1
    if method=="greedy":
        return max(live,key=lambda i:(live[i][0]<=goals,live[i][1]))
    if method=="easy":
        return max(live,key=lambda i:(live[i][0]<=goals,live[i][2]))
    if method not in ("path","share"):
        raise ValueError("planner")
    # Best discounted path to each uncalibrated goal for each possible first move.
    best = {}
    for j,(v,q,_) in live.items():
        by = np.zeros_like(confidence)
        by[v] = q
        active = [v]
        for _ in range(left-1):
            nxt = by.copy()
            for u in active:
                for b,p in adj[u]:
                    nxt[b] = max(nxt[b],by[u]*p*.75)
            active = np.flatnonzero(nxt>by)
            by = nxt
            if not active.size:
                break
        values = by[1:goals+1]
        best[j] = (values.max() if method=="path" else values.sum(),q)
    return max(live,key=best.get)


def plan(batch, draw, table, method, horizon=QUERIES):
    rate,fidelity = calibration(table)
    n,e = batch.kind.shape
    acquired = np.zeros((n,batch.nodes,net.SITES),np.int16)
    seen = np.zeros((n,batch.nodes),bool)
    seen[:,0] = True
    actions = np.full((n,horizon),-1,np.int16)
    for i in range(n):
        confidence = np.zeros(batch.nodes)
        confidence[0] = 1.
        tried = np.zeros(e,bool)
        for j in range(horizon):
            edge = next_edge(batch.endpoints[i],batch.kind[i],seen[i],confidence,tried,
                             horizon-j,rate,fidelity,batch.goals,method)
            if edge<0:
                break
            actions[i,j] = edge
            tried[edge] = True
            msg = draw[i,edge]
            if msg[0]<0:
                continue
            a,b = batch.endpoints[i,edge]
            if seen[i,b]:
                a,b = b,a
            if seen[i,b] or not seen[i,a]:
                raise ArithmeticError("invalid calibration")
            seen[i,b] = True
            acquired[i,b] = acquired[i,a]^msg
            confidence[b] = confidence[a]*fidelity[batch.kind[i,edge]]
    targets = slice(1,batch.goals+1)
    return acquired[:,targets],seen[:,targets],actions
