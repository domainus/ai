"""Two independent views of one unlabeled puzzle, and a differentiable update rule."""
from dataclasses import dataclass
import warnings

import numpy as np
import torch as T

from . import twins as t
from .domain import seed

N, REVISITS, H = 48,6,.1
K,M,D = t.K,t.M,t.D
OFF = np.kron(1-np.eye(K),np.ones((M,M))).astype(np.float32)


@dataclass(frozen=True)
class Lesson:
    sources: T.Tensor
    field: T.Tensor
    solve: T.Tensor
    p: float


def split(edges,uniform,p):
    """Factor A = X AND V. One random number per unordered off-site edge."""
    if not t.P<=p<=1. or edges.shape!=uniform.shape:
        raise ValueError("split")
    q = t.P/p
    x = np.maximum(edges,uniform<(p-t.P)/(1-t.P))*OFF
    v = np.maximum(edges,uniform>=(1-q)/(1-t.P))*OFF
    return x,v


def episode(key,world,n=N):
    z,y = t.exercise(key,world,n)
    rng = np.random.default_rng(seed("split-layer",key))
    u = np.triu(rng.random(z.edges.shape,dtype=np.float32),1)
    return (z.x,z.field,z.edges,u+u.swapaxes(-1,-2)),y


def present(rows,p):
    x,z,a,u = (np.stack(v) for v in zip(*rows,strict=True))
    solve,judge = split(a,u,p)
    return Lesson(*(T.from_numpy(v) for v in (x,z,solve)),p),T.from_numpy(judge)


def factors(s):
    """Retry only a nonconverging single-precision row, retaining its input."""
    try:
        return T.linalg.svd(s)
    except T.linalg.LinAlgError:
        if s.dtype!=T.float32 or not T.isfinite(s).all():
            raise
        if s.ndim>2:
            rows = [factors(row) for row in s]
            return tuple(T.stack(xs) for xs in zip(*rows,strict=True))
        warnings.warn("retrying one polar decomposition in float64",RuntimeWarning)
        w,d,v = T.linalg.svd(s.double())
        if not T.allclose((w*d)@v,s.double(),rtol=1e-10,atol=1e-10):
            raise ArithmeticError("polar reconstruction")
        return w.float(),d.float(),v.float()


class Polar(T.autograd.Function):
    """Polar factor on nonsingular square matrices, including tied singular values."""
    @staticmethod
    def forward(ctx,s):
        u,d,v = factors(s)
        ctx.save_for_backward(u,d,v)
        return u@v

    @staticmethod
    def backward(ctx,dy):
        u,d,v = ctx.saved_tensors
        w = u.mT@dy@v.mT
        return u@((w-w.mT)/(d[...,None]+d[...,None,:]))@v


def view(s):
    q = Polar.apply(s+H*T.eye(s.shape[-1],dtype=s.dtype))
    return (q-q.mT)*.5


def initial():
    return T.tensor(np.log(np.tile([.4]*4+[1.]*5+[.12],(REVISITS,1))),dtype=T.float32)


def unit(x):
    return T.nn.functional.normalize(x,dim=-1)


def scores(lesson,matrix):
    x = lesson.sources
    y = unit(t.frame.RHO*x+t.SINE*(x@matrix))
    return (lesson.field@y[...,None]).reshape(*x.shape[:2],K,M)


def vote(edges,q):
    return (edges@q.flatten(-2).unsqueeze(-1)).reshape_as(q)


def program(inputs,theta):
    """Erase state and train six times on the same boards. The split judge is external."""
    if theta.shape!=(REVISITS,10) or not T.isfinite(theta).all():
        raise ValueError("recipe")
    x = inputs.sources
    state = x.new_zeros((len(x),D,D))
    for params in theta.exp():
        b,g = params[:4],params[4:8]
        h = scores(inputs,view(state))
        q = (h*b[0]).softmax(-1)
        for i in range(4):
            q = (b[i]*h+(g[i]/t.P)*vote(inputs.solve,q)).softmax(-1)
        f = q-(h*b[-1]*params[8]).softmax(-1)
        ev = unit((f.flatten(-2).unsqueeze(-2)@inputs.field).squeeze(-2))
        add = x.mT@ev
        state = state+params[9]*(add-add.mT)
    return view(state)


def matrix_target(inputs,belief,judge,labels=None):
    """Expected link grade if labels are given. Otherwise use the independent judge."""
    with T.no_grad():
        if labels is None:
            m = vote(judge,belief)
        else:
            truth = T.nn.functional.one_hot(labels,M).to(inputs.sources.dtype)
            hit = (belief*truth).sum(-1)
            m = truth*(hit.sum(-1,keepdim=True)-hit).unsqueeze(-1)
            m = m*(1-t.P/inputs.p)
        d = (m-m.mean(-1,keepdim=True)).flatten(-2)
        y = (d.unsqueeze(-2)@inputs.field).squeeze(-2)
        return inputs.sources.mT@y
