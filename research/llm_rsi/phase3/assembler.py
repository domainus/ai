"""Compose a learning update from fresh proposals and observable graph agreement."""
from dataclasses import dataclass

import numpy as np

from . import twins as t, twins_learn as c

# One center per operation, with a bias and linear response to agreement.
INIT = np.array([[[.85,1.]]*4,[[0.,0.]]*4])
BASE = np.array([t.parse("C4"*4),t.parse("D3D8C5F4"),t.parse("F4"*4)])
# Independent public optimization at six prechosen score correlations (8251).
ORACLE = np.array([
    [[.44,.15,.38,.32],[.62,1.64,1.25,.51]],
    [[.67,.30,.69,.47],[.65,1.65,1.47,.85]],
    [[.89,.44,.97,1.11],[.72,1.84,1.97,1.35]],
    [[1.11,.83,1.43,1.60],[.73,1.83,2.25,2.25]],
    [[1.37,.98,1.75,1.99],[.79,1.82,2.25,2.25]],
    [[1.84,1.39,1.91,2.86],[.70,2.13,2.25,2.25]],
]).transpose(0,2,1)
WIDTH = .65


def offers(programs):
    if len(programs)!=6:
        raise ValueError("six proposals required")
    return np.array([t.parse(code) for code in programs]).reshape(24,2)


def context(x,edges):
    # Subtract the site means. Any common offset in scores or degrees cancels.
    d = edges.sum(-1).reshape(x.shape)
    value = ((x-x.mean(-1,keepdims=True))*(d-d.mean(-1,keepdims=True))).mean(0).sum()
    signal = value/(t.K*(t.K-1)*(1-t.P))
    return np.array([1.,np.clip((signal-.94)/.55,-1.5,1.5)])


def compose(theta,features,menu):
    center = np.einsum("a,aij->ij",features,theta)
    logits = -((center[:,None]-menu)**2).sum(-1)/(2*WIDTH**2)
    mass = t.soft(logits)
    rule = mass@menu
    residual = menu[None]-rule[:,None]
    jac = np.einsum("ij,ijk,ijl->ikl",mass,residual,residual)/WIDTH**2
    return rule,jac


def message(x,a,rule):
    q = [t.soft(rule[0,0]*x)]
    votes = []
    for beta,gain in rule:
        v = (a@q[-1].reshape(len(x),-1,1)).reshape(x.shape)/t.P
        votes.append(v)
        q.append(t.soft(beta*x+gain*v))
    ref = t.soft(rule[-1,0]*x)
    diff = (q[-1]-ref).reshape(len(x),-1)
    norm = np.linalg.norm(diff,axis=1,keepdims=True)
    return diff/norm.clip(min=1e-7),(q,votes,ref,norm)


def through_softmax(q,u):
    return q*(u-(q*u).sum(-1,keepdims=True))


def utility(theta,menu,x,a,grade,backward=True):
    features = context(x,a)
    rule,jac = compose(theta,features,menu)
    rule = rule.astype(x.dtype)
    f,(q,v,ref,norm) = message(x,a,rule)
    w = grade.reshape(f.shape)
    score = (w*f).sum(1,keepdims=True)
    value = float(score.mean())
    if not backward:
        return value
    du = (w-f*score*(norm>1e-7))/norm.clip(min=1e-7)
    dz = du.reshape(x.shape)
    grad = np.zeros_like(rule)
    grad[-1,0] = -(through_softmax(ref,dz)*x).sum()
    for i in range(3,-1,-1):
        b = through_softmax(q[i+1],dz)
        grad[i,0] += (b*x).sum()
        grad[i,1] = (b*v[i]).sum()
        dz = ((a.swapaxes(-1,-2)@b.reshape(len(x),-1,1))*(rule[i,1]/t.P)).reshape(x.shape)
    grad[0,0] += (through_softmax(q[0],dz)*x).sum()
    dcenter = np.einsum("ijk,ik->ij",jac,grad/len(x))
    return value,features[:,None,None]*dcenter


def update(s,z,ev,w,rule,project=True):
    f,_ = message(ev.scores,z.edges,rule.astype(np.float32))
    y = (f[:,None]@z.field)[:,0]
    if project:
        y = y-(w*y).sum(-1,keepdims=True)*w
    b = np.where(ev.accepted[:,None],ev.chosen,t.direction(y))
    raw = z.x.T@b
    return s+.35*(raw-raw.T)


@dataclass
class State:
    matrix: np.ndarray
    before: list
    counts: list
    schedule: list


def run(theta,menu,stream,fixed=None,project=True):
    s = np.zeros((t.D,t.D),np.float32)
    before,counts,schedule = [],[],[]
    for i,z in enumerate(stream):
        matrix = t.readout(s)
        ev,path,cost = t.observe(z,matrix)
        w = c.predict(z.x,matrix)
        rule = compose(theta,context(ev.scores,z.edges),menu)[0] if fixed is None else fixed[i]
        s = update(s,z,ev,w,rule,project)
        before.append(w)
        counts.append([int(ev.accepted.sum()),int(cost.sum())])
        schedule.append(rule)
    return State(t.readout(s),before,counts,schedule)
