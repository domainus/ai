"""Supervise all warehouse repairs using exact values on the public tree."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import order_teach as ot
from .domain import seed


def continuation(tree, score):
    """Depth-first value of each installed edit, stopping at the third level.

    This follows one child at each fork. The queue at deployment can
    fall back to a sibling if a node has no open children.
    """
    v = tree.hit.astype(float)
    for d in (3,2,1):
        i = np.flatnonzero(tree.depth==d)
        p = tree.parent[i]
        best = np.full(len(v),-np.inf)
        np.maximum.at(best,p,score[i])
        w = np.exp(score[i]-best[p])
        w /= np.bincount(p,weights=w)[p]
        np.add.at(v,p,w*v[i])
    return v


def design(g):
    return np.column_stack((g.depth,g.features,ot.X[g.context]))


class Ranker:
    def __init__(self, g, key, head=None, linear=False, short=False):
        self.head = head
        self.short = short
        x = design(g)[g.edges]
        self.mean = x.mean(0)
        self.sd = np.maximum(x.std(0),.1)
        self.data = self.tensor(g)
        d = self.data.size(1)
        with torch.random.fork_rng():
            torch.manual_seed(seed("parcel-net",key))
            if linear:
                self.net = nn.Linear(d,1)
            else:
                self.net = nn.Sequential(nn.Linear(d,48),nn.SiLU(),nn.Linear(48,1))
            nn.init.zeros_(self.net.weight if linear else self.net[-1].weight)
            nn.init.zeros_(self.net.bias if linear else self.net[-1].bias)
        params = [dict(params=self.net.parameters(),lr=.04 if linear else .012)]
        if head is not None:
            self.lora = head.init(key)
            params.append(dict(params=self.lora,lr=.0006))
        self.opt = torch.optim.AdamW(params)

    def tensor(self, g):
        x = np.clip((design(g)-self.mean)/self.sd,-4,4)
        if self.short:
            x = x[:,27:]
        return torch.tensor(x,dtype=torch.float32)

    def score(self, x, ctx):
        z = self.net(x).flatten()
        if self.head is not None:
            z = z+(self.head(self.lora)-self.head.base)[ctx]
        return z

    @torch.no_grad()
    def run(self, g):
        return self.score(self.tensor(g),g.context).double().numpy()

    def fit(self, g, ids, target, steps):
        x = self.data[ids]
        ctx = g.context[ids]
        y = torch.as_tensor(target[ids],dtype=torch.float32)
        for _ in range(steps):
            loss = F.binary_cross_entropy_with_logits(self.score(x,ctx), y)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        return float(loss.detach())


def train(g, key, name, head):
    linear = name=="linear"
    r = Ranker(g,key,head if name not in ("linear","net") else None,linear,name=="brief")
    ids = np.flatnonzero(g.depth==1) if name=="root" else g.edges
    solver = np.zeros(len(g.rows))
    for visit in range(6):
        if name in ("immediate","root"):
            target = g.hit
        elif name=="oracle":
            target = g.remaining<4
        else:
            target = continuation(g,solver)
        loss = r.fit(g,ids,target,8)
        if name not in ("uniform","root","oracle","immediate") and (name!="early" or visit<2):
            solver = 2*r.run(g)
        yield r,loss
