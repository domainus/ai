"""Two levels of paired search. An inherited log radius never contains a solver weight."""

from dataclasses import dataclass
import json

import numpy as np

from . import radius_menu, xor as x, xor_search as search
from .domain import seed

START=x.rule(a=5,b=-5,c=5,d=-5)
P=8
ROUNDS=3
VISITS=6
INNER=1.8
OUTER=2.6
LIMIT=2.
PROGRAMS=32


def unit(a):
    return a/np.maximum(1e-12,np.linalg.norm(a,axis=-1,keepdims=True))


def directions(logs,z):
    """Use identical Gaussian draws across teachers, normalized after scaling."""
    if z.shape[-1]!=logs.shape[-1] or not np.isfinite(logs).all() or abs(logs).max()>LIMIT:
        raise ValueError("bad optimizer")
    return unit(np.exp(logs[...,None,:])*z)


def symmetric(base,deltas,radius):
    shift=np.stack((deltas,-deltas),axis=-3)
    return base[...,None,None,:]+radius*shift


def combine(deltas,score):
    """Aggregate signed evidence from both sides of every direction."""
    if score.shape!=deltas.shape[:-2]+(2,deltas.shape[-2]) or not np.isfinite(score).all():
        raise ValueError("paired panel")
    signed=score[...,0,:]-score[...,1,:]
    return unit(np.einsum("...p,...pd->...d",signed,deltas))


def bank(role):
    programs=radius_menu.read(json.loads(radius_menu.OUT.read_bytes()),role)
    # Development calibration uses only the legal options at each state.
    a,history=x.tight(9180,8,32,128,True)
    centered=[]
    for op in history.T:
        _,moves,f=x.inspect(a,True)
        legal=moves==1
        mean=f.sum(1)/legal.sum(1)[:,None]
        centered.append((f-mean[:,None])[legal])
        x.step(a,op)
    rows=np.concatenate(centered)
    terms=programs/np.maximum(.2,rows.std(0))
    deviation=(rows@terms.T).std(0)
    if (deviation<1e-6).any():
        raise ValueError("constant program")
    return terms/deviation[:,None]


@dataclass
class Panel:
    rows: np.ndarray
    tapes: np.ndarray
    tests: np.ndarray
    t: int

    @classmethod
    def draw(cls,key,n,b,t=None):
        t=t or 4*n
        rows=x.tight(key,n,t,b)
        rng=np.random.default_rng(seed("radius",key,n,t))
        return cls(rows,rng.bit_generator.random_raw(b),rng.integers(0,1<<n,b,dtype=np.uint32),t)

    def run(self,w):
        times,paths=x.solve(self.rows,self.tapes,w,self.t)
        stats=search.replay(self.rows,paths,self.tests)
        if not (np.array_equal(stats[:,0],times>=0) and (stats[:,0]<=stats[:,1]).all()
                and (times[times>=0]==self.t).all()):
            raise ArithmeticError("invalid program")
        return stats

    def grade(self,w):
        exact,spot,depth=self.run(w).mean(0)
        return exact,spot,depth/self.t


class School:
    """Fresh lower-level search problems and an independent jury."""

    def __init__(self,key,basis,pool,spot=False):
        self.basis=basis
        self.pool=pool
        self.spot=int(spot)
        self.panels=[Panel.draw(seed(key,"fit",j),8,48) for j in range(ROUNDS)]
        self.jury=Panel.draw(seed(key,"jury"),9,192)
        self.z=np.random.default_rng(seed(key,"inner")).normal(size=(ROUNDS,P,PROGRAMS))

    def grade(self,panel,c):
        w=START+c.reshape(-1,PROGRAMS)@self.basis
        stats=np.array(list(self.pool.map(panel.grade,w))).reshape(c.shape[:-1]+(3,))
        return stats[...,self.spot]+.15*stats[...,2],stats

    def train(self,logs,initial=0.,noise=None):
        c=np.zeros_like(logs)+initial
        gradients=[]
        rewards=[]
        for z,panel in zip(self.z if noise is None else noise,self.panels,strict=True):
            d=directions(logs,z)
            pay,obs=self.grade(panel,symmetric(c,d,INNER))
            v=combine(d,pay)
            c=c+.6*INNER*v
            gradients.append(v)
            rewards.append(obs.reshape(-1,3).mean(0))
        return c,np.stack(gradients),np.array(rewards)

    def compare(self,c):
        return self.grade(self.jury,c)


def outer(school,installed,searcher,z):
    """One optimizer update. The parametric rule in directions() applies twice."""
    d=directions(searcher,z)
    edits=np.clip(symmetric(installed,d,OUTER),-LIMIT,LIMIT)
    c,_,work=school.train(edits)
    pay,stats=school.compare(c)
    # Use the actual secant, especially when a proposed log radius clips.
    v=combine(unit(edits[0]-edits[1]),pay)
    after=np.clip(installed+.7*OUTER*v,-LIMIT,LIMIT)
    return after,dict(score=pay.tolist(),fit=work.tolist(),jury=stats.mean((0,1)).tolist())


def flat(school,key,incumbent):
    """Spend all 16 searches directly on solvers. Also estimate unsigned priorities."""
    rng=np.random.default_rng(key)
    size=(ROUNDS,2*P,P,PROGRAMS)
    z=rng.normal(size=size)
    z[:,0]=school.z
    c,g,work=school.train(np.zeros((2*P,PROGRAMS)),incumbent,z)
    pay,stats=school.compare(c)
    i=int(pay.argmax())
    return c[i],g[0].mean(0),dict(winner=i,score=pay.tolist(),fit=work.tolist(),jury=stats.mean(0).tolist())
