"""Public SQL feedback changes both a matching model and a compiler of training tests."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax,log_softmax,logsumexp

from . import scope_code as code,scope_metric as m,scope_price as price

task=m.task
N=16
DEPTH=6
BUDGET=168
MODES={"strong":0.,"blind":.04}
PRICED=("live","first","naive","start","price","once")
LEARN=("live","first","naive","full")
ARMS=(*PRICED,"full","fixed","plug","easy","manual","flat")
RIDGE=3.


def public(key,folds,b,n=N):
    ref,new,y=task.roster(key,folds,n,b)
    rng=np.random.default_rng(task.seed("flips",key,n))
    # Only one incoming table is exposed for each practice vendor.
    return ref,new[:,0],y[:,0],rng.random((b,n-1))


def initial():
    return np.array([0.,0.,4.,0.,0.,0.,0.,0.])


def covariates(kernels,examples,ref,new):
    x,y=(k[new[:,None],ref] for k in kernels)
    u,v=(m.metric(k,examples,4.,True)(ref,new) for k in kernels)
    return 10*np.stack([x,y,u,v,x*x,y*y,(u-x)**2,(v-y)**2],-1).astype(np.float64)


def evidence(x,book,flip,naive=False):
    """The likelihood of the observed path, including aborts and abstentions."""
    n=x.shape[1]
    if naive:
        return x[book.row],np.where(np.eye(n)[book.match],0.,-np.inf)
    row,mask,result=book.trace.T
    miss=((mask[:,None]>>np.arange(n))&1)!=result[:,None]
    count=np.zeros(x.shape[:2],int)
    np.add.at(count,row,miss)
    used=np.unique(row)
    logl=count[used]*np.log(flip/(1-flip)) if flip else np.where(count[used],-np.inf,0.)
    return x[used],logl


def update(batches):
    """Fit practice SQL observations using the descriptors seen before asking."""
    x=np.concatenate([a for a,b in batches])
    logl=np.concatenate([b for a,b in batches])
    if not len(logl):
        return initial()
    def loss(w):
        lp=log_softmax(x@w,axis=1)
        p=np.exp(lp)
        target=softmax(lp+logl,axis=1)
        d=w-initial()
        l=-logsumexp(lp+logl,axis=1).sum()+.5*RIDGE*(d@d)
        return l,np.einsum("ij,ijk->k",p-target,x)+RIDGE*d
    fit=minimize(loss,initial(),jac=True,method="L-BFGS-B",bounds=[(-12,12)]*x.shape[-1],
                 options=dict(ftol=1.e-10,maxiter=64))
    if not fit.success or not np.isfinite(fit.fun):
        raise ArithmeticError(fit.message)
    return fit.x


@dataclass
class Writer:
    arm: str
    examples: list
    head: np.ndarray

    def decide(self,kernels,ref,new):
        order=np.arange(len(new))
        weight=np.ones(len(new))
        x=None
        if self.arm=="flat":
            z=np.zeros(ref.shape)
        elif self.arm=="fixed":
            z=40.*kernels[0][new[:,None],ref].astype(np.float64)
        elif self.arm=="plug":
            z=40.*m.metric(kernels[0],self.examples,4.,True)(ref,new).astype(np.float64)
        elif self.arm in (*LEARN,"start"):
            x=covariates(kernels,self.examples,ref,new)
            z=x@self.head
        elif self.arm in ("easy","manual","price","once"):
            z=sum(20.*m.metric(k,self.examples,4.,True)(ref,new).astype(np.float64) for k in kernels)
        else:
            raise ValueError("unknown test policy")
        if self.arm in ("live","first","naive","start","price","manual","full"):
            value=m.benefit(kernels[0],self.examples,ref,new)
            slope=(softmax(z,axis=1)*value).sum(1)
            if slope.std()>1.e-7:
                weight=np.exp(.18*np.clip((slope-slope.mean())/slope.std(),-2,2))
        if self.arm in ("manual","easy","full"):
            mass=softmax(z,axis=1)
            depth=np.stack([code.compile_tree(q).depths() for q in z])
            priority=-np.log((depth*mass).sum(1))
            order=np.argsort(-(priority+np.log(weight)),kind="stable")
        return z,order,weight,x

    def teach(self,kernels,panel,mode,budget):
        ref,new,y,uniforms=panel
        z,order,weight,x=self.decide(kernels,ref,new)
        service=code.service(y,uniforms<MODES[mode])
        if self.arm in PRICED:
            book=price.harvest(z,weight,service,budget,self.arm=="once")
        else:
            book=code.collect(z,order,service,budget)
        i,j=book.row,book.match
        pairs=np.column_stack([new[i],ref[i,j]])
        batch=evidence(x,book,MODES[mode],self.arm=="naive") if self.arm in LEARN else None
        return pairs,batch,book


def fit(kernels,panels,mode,arm):
    """A successor inherits only the completed pairs, features and labels, never the truth."""
    t=perf_counter()
    batches=[]
    archive=[]
    head=initial()
    history=[dict(end=0,head=head.tolist())]
    logs=[]
    for panel in panels:
        prev=Writer(arm,archive,head)
        pairs,batch,book=prev.teach(kernels,panel,mode,BUDGET)
        batches.append(batch)
        archive.extend(pairs.tolist())
        if arm in LEARN and (arm!="first" or len(batches)==1):
            head=update(batches)
        history.append(dict(end=len(archive),head=head.tolist()))
        logs.append(book)
    elapsed=perf_counter()-t
    # Public diagnostics run after all learning.
    rows=[summarize(y,b) for (_,_,y,_),b in zip(panels,logs,strict=True)]
    return dict(arm=arm,archive=archive,history=history,seconds=elapsed,probes=rows)


def summarize(y,book):
    i,j=book.row,book.match
    return dict(row=i.tolist(),answer=j.tolist(),depth=book.size.tolist(),
                trace=book.trace.tolist(),errors=int((y[i]!=j).sum()))


def snapshot(run,g,head=None):
    hist=run["history"]
    return Writer(run["arm"],run["archive"][:hist[g]["end"]],
                  np.array(hist[g if head is None else head]["head"]))
