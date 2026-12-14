"""Exact idealized deadline score and its derivative through one AdamW step."""

from math import sqrt

import torch
from torch.nn import functional as F


def executions(g):
    """Unroll the three-replay priority queue. One row per legal selection."""
    cases = [(job,tuple(g.children(job))) for job in range(g.n)]
    for t in range(3):
        inputs, outputs, picks, more = [], [], [], []
        for prev,queue in cases:
            if not queue:
                continue
            depth = max(g.depth[j] for j in queue)
            for j in queue:
                if g.depth[j]!=depth:
                    continue
                k = len(picks)
                inputs.append(prev)
                outputs.append(g.job[j] if g.hit[j] else g.n)
                picks.append(j)
                if not g.hit[j] and t<2:
                    next_ = tuple(q for q in queue if q!=j)+tuple(g.children(j))
                    more.append((k,next_))
        if not picks:
            break
        yield tuple(torch.tensor(x,dtype=torch.long) for x in (inputs,outputs,picks))
        cases = more


class Exam:
    def __init__(self,g):
        self.n = g.n
        self.levels = tuple(executions(g))

    def probability(self, logits):
        """Ideal continuous iid Gumbels, with strict depth priority."""
        old = logits.new_ones(self.n)
        total = logits.new_zeros(self.n+1)
        for prev, job, node in self.levels:
            z = logits[node]
            high = old.new_full(old.shape,-torch.inf).scatter_reduce_(0,prev,z.detach(),"amax")
            value = (z-high[prev]).exp()
            denom = torch.zeros_like(old).index_add_(0,prev,value)
            old = old[prev]*value/denom[prev]
            total = total.index_add(0,job,old)
        return total[:self.n]


def weights(r):
    return tuple(p for group in r.opt.param_groups for p in group["params"])


def adam(r, g, target, *, create_graph=False):
    """Pure next step. Same moments and rates as the training optimizer."""
    i = g.edges
    w = weights(r)
    loss = F.binary_cross_entropy_with_logits(r.score(r.data[i],g.context[i]),target[i])
    grad = iter(torch.autograd.grad(loss,w,create_graph=create_graph))
    new = []
    for group in r.opt.param_groups:
        lr = group["lr"]
        a,b = group["betas"]
        for x in group["params"]:
            state = r.opt.state.get(x,{})
            t = int(state.get("step",0))+1
            y = next(grad)
            u = state.get("exp_avg",torch.zeros_like(x)).lerp(y,1-a)
            v = b*state.get("exp_avg_sq",torch.zeros_like(x))+(1-b)*y.square()
            # At zero moments and zero gradient, x/(|x|+eps) has
            # derivative 1/eps. Use the continuous first derivative.
            scale = torch.sqrt(torch.where(v>0,v,torch.ones_like(v)))/sqrt(1-b**t)
            denom = torch.where(v>0,scale,torch.zeros_like(v))+group["eps"]
            new.append((1-lr*group["weight_decay"])*x-lr/(1-a**t)*u/denom)
    return tuple(new)


def logits(r, g, w):
    d = dict(zip(dict(r.net.named_parameters()),w))
    z = torch.func.functional_call(r.net,d,(r.tensor(g),)).flatten()
    if r.head is not None:
        z = z+(r.head(w[-2:])-r.head.base)[g.context]
    return 2*z.double()
