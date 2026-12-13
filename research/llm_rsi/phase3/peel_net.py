"""Train a test policy on the labels its own differential tests produce."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch
from torch import nn

from . import peel, write_rule as r


def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def digest(*arrays):
    h=sha256()
    for a in arrays:
        h.update(str((a.dtype.str,a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(4*67,40),nn.SiLU(),nn.Linear(40,24),nn.SiLU(),
                                nn.Linear(24,1))

    def forward(self,x):
        return (self.body(x)-self.body(-x)).squeeze(-1)


def start(key):
    torch.manual_seed(key)
    net=Net()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,foreach=False)
    return net,opt


def responses(book,x,y,entry):
    """Run the Qwen programs on observable histories. P is the latest design mean."""
    b,t,_=x.shape
    step=t//12
    stats=r.estimates(x,y)
    gate=np.zeros((b,8))
    gate[:,:4]=np.array([1.,step<2,2<=step<4,step==4])
    if step>1:
        gate[:,4]=y[:,-12:].max(1)>y[:,:-12].max(1)
        gate[:,5]=1-gate[:,4]
    mean=x[:,-12:].mean(1)
    bias=2*mean-1
    signals=np.concatenate([stats,bias[:,None],entry[:,None]*2.-1],1)
    shaped=np.concatenate([signals,np.sign(signals),np.clip(signals,-1,1)],1)
    common=(gate@book.transpose(1,0,2,3).reshape(8,-1)).reshape(b,len(book),-1)
    local=np.where(abs(stats[:,0:1])<.5,book[:,6].reshape(len(book),-1)@shaped,
                   book[:,7].reshape(len(book),-1)@shaped)
    basis=r.rms(common@shaped+local)
    center=y[:,-12:]-y[:,-12:].mean(1,keepdims=True)
    d=((x[:,-12:]-mean[:,None])*center[...,None]).sum(1)
    d/=center.std(1,keepdims=True)*np.sqrt(12*mean*(1-mean))+1e-7
    best=x[np.arange(b),t-12+y[:,-12:].argmax(1)]*2.-1
    features=np.concatenate([basis,d[:,None],best[:,None],bias[:,None]],1)
    return features.transpose(0,2,1).astype("f"),stats[:,1]


def ndtr(x):
    return torch.special.ndtr(torch.from_numpy(x)).numpy()


def design(noise,logits):
    """Balanced per-field random counts with uniform assignment to trial slots."""
    rank=noise.argsort(1,kind="stable").argsort(1)
    offset=np.minimum(ndtr(noise.mean(1)*np.sqrt(12)),np.nextafter(1.,0.))
    return rank+offset[:,None]<12*ndtr(logits)[:,None]


@dataclass(frozen=True)
class Transcript:
    entry: np.ndarray
    queries: np.ndarray
    rewards: np.ndarray

    def inputs(self,book):
        blocks=[responses(book,self.queries[:,:t],self.rewards[:,:t],self.entry)[0]
                for t in range(12,49,12)]
        return np.concatenate(blocks,axis=-1)


@dataclass(frozen=True)
class Agent:
    net: Net
    source: str="net"

    @torch.no_grad()
    def decide(self,x,ridge,t):
        # Give all fixed collectors the identical network-forward charge.
        z=self.net(torch.from_numpy(x)).numpy().astype(float)
        if self.source=="net":
            return z
        if self.source=="flat":
            return np.zeros_like(z) if t<48 else 1.25*ridge
        if self.source=="sharp":
            return 1.9*ridge
        if self.source=="g0":
            return 1.25*ridge
        if self.source=="vote":
            return 1.25*r.rms(x[...,(t//12-1)*67:(t//12)*67-3].astype(float).mean(-1))
        raise ValueError("unknown source")


def collect(actor,book,tape,submit,reader=None):
    """Access only scores of proposed practice words. Never supply report incidence."""
    b,n=tape.initial.shape
    z=np.zeros((b,n))
    x=np.zeros((b,n,268),dtype="f")
    queries=np.empty((b,48,n),bool)
    scores=np.empty((b,48))
    for j in range(4):
        a=12*j
        t=a+12
        trials=design(tape.noise[:,a:t],z)
        queries[:,a:t]=trials
        scores[:,a:t]=submit(trials)
        features,ridge=responses(book,queries[:,:t],scores[:,:t],tape.initial)
        x[...,j*67:(j+1)*67]=features
        policy=reader if reader is not None and t==48 else actor
        z=policy.decide(x,ridge,t)
    answer=np.where(z==0,tape.initial,z>0)
    return Transcript(tape.initial,queries,scores),x,answer,z


@dataclass(frozen=True)
class Lesson:
    transcript: Transcript
    target: np.ndarray
    count: np.ndarray
    audit: dict


def lessons(collector,book,bank,mode,reader=None):
    trace,x,word,z=collect(collector,book,bank.tape,lambda v:bank.score(v,mode),reader)
    order=np.argsort(abs(z),axis=1,kind="stable")
    values=[]
    def submit(v):
        scores=bank.score(v[:,None],mode,True)[:,0]*32
        values.append(scores)
        return scores
    target,known,_=peel.scan(word,order,submit)
    vals=np.stack(values,1)
    deltas=np.abs(vals[:,1:]-np.maximum.accumulate(vals,axis=1)[:,:-1])
    count=np.zeros_like(z)
    np.put_along_axis(count,order,deltas*(2 if mode=="strong" else 1),axis=1)
    if not np.array_equal(count>0,known):
        raise ArithmeticError("missing contrast")
    labels=known&target
    audit=dict(queries=digest(trace.entry,trace.queries,trace.rewards),scan=digest(word,order,vals),
               emitted=digest(labels,count),certified=int(known.sum()),corrected=int((target!=word).sum()),
               before=float(vals[:,0].mean()/32),after=float(vals.max(1).mean()/32),
               first=dict(entry=np.packbits(trace.entry[0]).tobytes().hex(),
                          trials=[t.tobytes().hex() for t in np.packbits(trace.queries[0],axis=-1)],
                          scores=trace.rewards[0].tolist(),word=np.packbits(word[0]).tobytes().hex(),
                          order=order[0].tolist(),values=vals[0].tolist()))
    return Lesson(trace,labels,count,audit),x


def update(learner,lesson,x,key):
    net,opt=learner
    weights=torch.from_numpy(np.sqrt(lesson.count)).float()
    weights/=weights.mean().clamp_min(1e-6)
    label=torch.from_numpy(lesson.target).float()
    inputs=torch.from_numpy(x)
    rng=torch.Generator().manual_seed(key)
    for _ in range(2):
        for ids in torch.randperm(len(x),generator=rng).split(16):
            batch=inputs[ids,None].repeat(1,4,1,1).view(len(ids),4,x.shape[1],4,67)
            for j in range(3):
                batch[:,j,:,j+1:]=0
            logits=net(batch.flatten(-2))
            loss=nn.functional.softplus((1-2*label[ids,None])*logits)
            opt.zero_grad()
            (loss*weights[ids,None]).mean().backward()
            opt.step()
