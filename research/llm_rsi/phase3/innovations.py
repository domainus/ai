"""Can removing future randomness teach a better credit rule? Public XOR diagnostic."""

from dataclasses import dataclass
import json
from time import perf_counter

import numpy as np

from . import fence, xor as x, xor_credit, xor_search

KEY=9196
POLICY=3*x.rule(a=1,b=-1,c=1,d=-1)


def residual(hit,increment):
    """Column j removes all innovations from j onward, including j."""
    return hit[:,None]-increment[:,::-1].cumsum(1)[:,::-1]


@dataclass
class Tape:
    hit:np.ndarray
    alive:np.ndarray
    mass:np.ndarray
    context:np.ndarray
    score:np.ndarray
    tangent:np.ndarray
    work:dict

    def value(self,w):
        return np.clip(self.context@w,0.,1.)

    def teach(self,w):
        v=self.value(w)
        delta=v*(self.alive-self.mass)
        target=residual(self.hit,delta)+delta
        # Fit only on surviving chosen actions. No pooling across iterations.
        keep=self.alive
        z=self.context[keep]
        return np.linalg.solve(z.T@z+np.eye(z.shape[1]),z.T@target[keep])

    def predict(self,w):
        v=self.value(w)
        z=residual(self.hit,v*(self.alive-self.mass))
        g=self.score*(z-v*self.mass)[...,None]+self.tangent*v[...,None]
        return z[:,0],g.sum(1)


def tape(key,n,h,b,k,cap):
    a,keys,_,_=xor_credit.panel(key,n,h,b,k)
    length,path,score,stats=xor_credit.trace(a,keys,POLICY,h,steps=True)
    hit=length==h
    trial=xor_search.replay(a,path,np.zeros(len(a),np.uint32))
    if not np.array_equal(trial[:,0],hit):
        raise ArithmeticError("program replay")
    alive=np.zeros_like(path,bool)
    mass=np.zeros_like(path,float)
    tangent=np.zeros_like(score)
    work=dict(nodes=int(np.minimum(trial[:,2]+1,h).sum()),proofs=0,expanded=0,unknown=0)
    for j in range(h):
        rows=np.flatnonzero(path[:,j]>=0)
        if not len(rows):
            break
        state=a[rows]
        moves=path[rows,j]
        if j==h-1:
            alive[rows,j]=True
            mass[rows,j]=1
            break
        _,status,cue=x.inspect(state,True)
        i,m=np.where(status>0)
        child=state[i]
        x.step(child,m)
        check=fence.prove(child,h-j-1,cap)
        work["proofs"]+=len(i)
        work["expanded"]+=int(check.visits.sum())
        work["unknown"]+=int((check.status==0).sum())
        safe=np.zeros_like(status,bool)
        safe[i,m]=check.status>=0
        z=np.where(status>0,cue@POLICY,-np.inf)
        p=np.exp(z-z.max(1,keepdims=True))
        p/=p.sum(1,keepdims=True)
        q=(p*safe).sum(1)
        mass[rows,j]=q
        alive[rows,j]=safe[np.arange(len(rows)),moves]
        tangent[rows,j]=np.einsum("ba,bad->bd",p*(safe-q[:,None]),cue)
        x.step(state,moves)
        a[rows]=state
    if not alive[hit].all():
        raise ArithmeticError("false death certificate")
    deg,_,entropy,sq=np.moveaxis(stats,2,0)
    f=np.broadcast_to(np.arange(h)/h,path.shape)
    phi=np.stack([np.ones_like(f),f,f*f,np.log(deg.clip(min=1)),entropy,sq,1-mass],-1)
    return Tape(hit,alive,mass,phi,score,tangent,work)


def metric(test,w,k):
    p,g=test.predict(w)
    def within(x):
        return float(x.reshape(-1,k,*x.shape[1:]).var(1,ddof=1).sum()/ (len(x)//k))
    return dict(rule=w.tolist(),mean=float(p.mean()),variance=within(p),gradient=within(g))


def study(n,h,cap,b=256,r=96,k=16):
    fit=tape(x.seed(KEY,"fit"),n,h,b,1,cap)
    test=tape(x.seed(KEY,"read"),n,h,r,k,cap)
    w=np.zeros(fit.context.shape[-1])
    history=[]
    for j in range(7):
        history.append(metric(test,w,k))
        if j<6:
            w=fit.teach(w)
    return dict(n=n,h=h,cap=cap,fit=b,read=r,tries=k,fit_work=fit.work,read_work=test.work,
                hits=int(test.hit.sum()),unit=metric(test,np.eye(len(w))[0],k),rows=history)


if __name__=="__main__":
    start=perf_counter()
    panels=[study(7,23,64),study(8,34,128)]
    for row in panels:
        print(row["n"],row["read_work"])
        for j in [0,1,6]:
            print(j,row["rows"][j])
    with (x.HERE/f"innovations-{KEY}.json").open("x") as file:
        print(json.dumps(dict(key=KEY,rows=panels,seconds=perf_counter()-start),
                         sort_keys=True,allow_nan=False),file=file)
