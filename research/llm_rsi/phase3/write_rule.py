"""One update rule operates on SQL fixture vectors and on its own enable bits."""

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from . import write_menu as writer
from .domain import HERE

ROUNDS=4
WIDTH=12
N=64
STATS=len(writer.SIGNALS)
SHAPES=len(writer.SHAPES)
GATES=len(writer.GATES)
GUIDE=1.25


def compile_code(strings):
    out=np.zeros((len(strings),GATES,SHAPES,STATS))
    for i,line in enumerate(strings):
        if len(line)!=11 or line[-1]!="|" or line[2]==line[7]:
            raise ValueError("program")
        for j in (0,5):
            sign,digit,signal,shape,gate=line[j:j+5]
            if sign not in "+-" or digit not in "123456789":
                raise ValueError("term")
            idx=(i,writer.GATES.index(gate),writer.SHAPES.index(shape),writer.SIGNALS.index(signal))
            out[idx]=int(sign+digit)
    return out


def load(role):
    data=json.loads(writer.OUT.read_bytes())
    if any(sha256((HERE/k).read_bytes()).hexdigest()!=v for k,v in data["hashes"].items()):
        raise ValueError("model interface drift")
    code=[x for row in data["programs"][role] for x in row["raw"]]
    if len(code)!=N:
        raise ValueError("program count")
    return compile_code(code)


def activate(bits,book):
    if bits.dtype!=bool or bits.shape[-1]!=len(book):
        raise ValueError("mask")
    return (bits@book.reshape(len(book),-1)).reshape(*bits.shape[:-1],*book.shape[1:])


def hand(signal):
    out=np.zeros((GATES,SHAPES,STATS))
    out[0,0,writer.SIGNALS.index(signal)]=1
    return out


def rms(a):
    s=np.sqrt(np.mean(a*a,axis=-1,keepdims=True))
    return np.divide(a,s,out=np.zeros_like(a,dtype=float),where=s>1e-12)


def estimates(x,y):
    """Paired batch of histories B×T×N. Within-round centering for adaptive designs."""
    b,t,n=x.shape
    a=x.reshape(b,-1,WIDTH,n)*2.-1
    a=(a-a.mean(2,keepdims=True)).reshape(b,t,n)
    targets=y.reshape(b,-1,WIDTH)
    z=(targets-targets.mean(2,keepdims=True)).reshape(b,t)
    vote=(z[...,None]*a).sum(1)
    recent=(z[:,-WIDTH:,None]*a[:,-WIDTH:]).sum(1)
    order=targets[:,:,None,:]-targets[:,:,:,None]
    rank=np.sign(order).sum(2).reshape(b,t)
    ranked=(rank[...,None]*a).sum(1)
    gram=a@a.swapaxes(1,2)+np.eye(t)*(t/4)
    fitted=(a.swapaxes(1,2)@np.linalg.solve(gram,z[...,None]))[...,0]
    selected=y>=np.sort(y,axis=1)[:,[-(t//4)]]
    elite=((2.*x-1)*selected[...,None]).sum(1)
    leader=x[np.arange(b),y.argmax(1)]*2.-1
    return rms(np.stack([vote,fitted,ranked,elite,recent,leader],axis=1))


def decide(rule,entry,old,x,y):
    step=y.shape[1]//WIDTH
    if step:
        if not np.isfinite(y).all() or y.max()>1 or y.min()<0:
            raise ValueError("invalid scores")
        f=estimates(x,y)
    else:
        f=np.zeros((len(entry),6,entry.shape[1]))
    won=(y[:,-WIDTH:].max(1)>y[:,:-WIDTH].max(1)) if step>1 else np.zeros(len(entry),bool)
    p=np.concatenate([f,old[:,None],entry[:,None]*2.-1],axis=1)
    gates=np.zeros((len(entry),GATES))
    gates[:,:6]=np.array([1.,step<2,2<=step<ROUNDS,step==ROUNDS,0.,0.])
    if step>=2:
        gates[:,4]=won
        gates[:,5]=~won
    base=(rule*gates[...,None,None]).sum(1)
    shaped=np.stack([p,np.sign(p),p.clip(-1,1)],axis=1)
    def combine(w):
        return (w[...,None]*shaped).sum((1,2))
    local=np.where(abs(f[:,0])<.5,combine(rule[:,6]),combine(rule[:,7]))
    return rms(combine(base)+local)


@dataclass(frozen=True)
class Tape:
    initial: np.ndarray
    noise: np.ndarray


def tape(key,batch,n):
    rng=np.random.default_rng(key)
    return Tape(rng.random((batch,n))<.5,rng.normal(size=(batch,ROUNDS*WIDTH,n)))


def run(rules,inputs,evaluate,strength=GUIDE):
    """Rules B×gate×shape×signal. No per-report feedback, entry uses no score."""
    start=inputs.initial
    if rules.shape!=(len(start),GATES,SHAPES,STATS) or start.dtype!=bool:
        raise ValueError("batch")
    x=np.empty(inputs.noise.shape,bool)
    y=np.empty(x.shape[:-1])
    old=np.zeros_like(start,dtype=float)
    for i in range(0,WIDTH*ROUNDS+1,WIDTH):
        old=decide(rules,start,old,x[:,:i],y[:,:i])
        if i==WIDTH*ROUNDS:
            break
        section=slice(i,i+WIDTH)
        x[:,section]=inputs.noise[:,section]+strength*old[:,None]>0
        z=evaluate(x[:,section])
        if z.shape!=y[:,section].shape:
            raise ValueError("feedback shape")
        y[:,section]=z
    return np.where(old==0,start,old>0),x,y
