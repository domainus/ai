"""Differentiate a graph verifier's lesson through a newly fitted SQL learner."""

import numpy as np
from scipy.special import expit
import torch

from . import cascade_trial as a

c,q = a.c,a.q


def real(x):
    return torch.as_tensor(x,dtype=torch.float64)


def book(z,k):
    """Entropy-regularized k-of-n assignment, with implicit derivative of the price."""
    if z.ndim!=1 or not 0<k<len(z) or not torch.isfinite(z).all():
        raise ValueError("lesson scores or capacity")
    raw = z.detach().numpy()
    lo,hi = raw.min()-50,raw.max()+50
    for _ in range(64):
        mid = (lo+hi)/2
        if expit(raw-mid).sum()>k:
            lo = mid
        else:
            hi = mid
    u = real(expit(raw-mid))
    v = u*(1-u)
    if v.sum()<1.e-8 or abs(u.sum().item()-k)>1.e-7:
        raise ArithmeticError("ill-conditioned assignment")
    # Local linearization. Value u, exact first derivative, no higher derivatives.
    dz = z-z.detach()
    return u+v*(dz-(v@dz)/v.sum())


def normalize(x,k):
    return x/(x@k*x).sum(-1,keepdim=True).clamp_min(.1).sqrt()


class Graph:
    def __init__(self,m):
        self.x,self.z = real(m.room.x),real(m.room.z)
        self.i,self.j = torch.as_tensor(m.left),torch.as_tensor(m.right)
        self.types = torch.as_tensor(m.types,dtype=torch.long)
        self.n = torch.bincount(self.types)
        self.prior = real(m.origin)
        self.start = real(m.start)
        self.fixed = torch.cat([torch.ones_like(self.start[:,None]),real(m.static)],1)

    def matrix(self,b):
        u = b.new_zeros((len(self.x),)*2).index_put((self.i,self.j),b)
        return u+u.T

    def words(self,g):
        z,r = self.z,self.prior
        d = z.T@(g.sum(1,keepdim=True)*z-g@z)
        h = torch.linalg.solve(torch.eye(len(r),dtype=z.dtype)+4*r@d,r)
        return (h+h.T)/2

    def context(self,g):
        x = self.x
        d = x.shape[1]
        v = g@x
        diff = x.T@(g.sum(1,keepdim=True)*x-v)
        inv = torch.linalg.inv((.5*d/g.triu(1).sum())*diff+.15*torch.eye(d,dtype=x.dtype))
        p = inv@(x.T@v)@inv
        return p*(d**.5/p.norm())

    def lesson(self,z,k=c.LESSONS):
        g = self.matrix(book(z,k))
        return self.words(g),self.context(g)

    def features(self,z,k=c.LESSONS):
        p = z.sigmoid()
        i,j = self.i,self.j
        g = self.matrix(p)
        joint = (g@g)[i,j]
        d = g.sum(1)
        low,high = torch.minimum(d[i],d[j])-p,torch.maximum(d[i],d[j])-p
        sums = p.new_zeros(len(self.n)).index_add(0,self.types,p)
        total = (sums[self.types]-p).clamp_min(0)
        h = self.words(self.matrix(p**4))
        norm = (self.z@h*self.z).sum(-1)
        raw = (self.z@h@self.z.T)[i,j]
        cos = raw/(norm[i].clamp_min(.1)*norm[j].clamp_min(.1)).sqrt()
        dist = norm[i]+norm[j]-2*raw
        denom = 1-4*p**4*dist
        if torch.any(denom<=0):
            raise ArithmeticError("invalid deletion")
        rem = dist/denom
        ctx = self.context(self.matrix(book(z,k)))
        y = normalize(self.x,ctx)
        learned = (y@ctx@y.T)[i,j]
        dyn = torch.stack([z,p,joint,joint.clamp_min(1.e-30).sqrt(),low,high,total.log1p(),total/self.n[self.types],
                           cos,dist,rem,learned],1)
        scaled = (dyn-dyn.mean(0))/(dyn.std(0,correction=0)+1.e-6)
        return torch.cat([self.fixed,scaled.clamp(-5,5)],1)


def data(inputs,fold,key,eps,count=64):
    task,y = q.r.school(key,[fold],8,count)
    loglike,bits = q.r.answers(y,key,eps)
    idx = np.stack([task.a,task.b,task.x,task.z])
    return (real(inputs[1][idx]),real(inputs[0][idx]),real(loglike)),bits


def align(left,right):
    """Log P(target column | source row), marginalizing the shared old index."""
    match = torch.logsumexp(left[...,None,:]+right[...,None,:,:],-1)
    return match.log_softmax(-1)


def loss(kernels,quiz):
    """Observed SQL reply NLL under two independent soft alignments, per row."""
    h,p = kernels
    z,x,y = quiz

    def side(v,H):
        old,new = normalize(v,H).chunk(2)
        return new@H@(old-old.mean(-2,keepdim=True)).transpose(-1,-2)
    left,right = (12*(side(z,h)+.5*side(x,p))).log_softmax(-1)
    return -torch.logsumexp(y+align(left,right),-1).mean()


def train(graph,w,quiz,depth=6,k=c.LESSONS,teacher=None):
    """Return all partial derivatives before tying together the repeated rule."""
    coords = real(np.broadcast_to(w,(depth,len(w))).copy()).requires_grad_()
    z = graph.start
    for g,v in enumerate(coords):
        z = graph.features(z,k)@(v if teacher is None or g==depth-1 else real(teacher))
    value = loss(graph.lesson(z,k),quiz)
    value.backward()
    grad = coords.grad.numpy()
    if not torch.isfinite(value) or not np.isfinite(grad).all():
        raise ArithmeticError("invalid teaching gradient")
    return value.item(),grad


@torch.no_grad()
def deploy(graph,w,depth=6,k=c.LESSONS):
    z = graph.start
    for _ in range(depth):
        z = graph.features(z,k)@real(w)
    h,p = graph.lesson(z,k)
    return a.t.Rule(h.numpy(),p.numpy()),z.numpy()
