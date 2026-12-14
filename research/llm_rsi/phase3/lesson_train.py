"""37B public SQL lessons. The learner receives bit transcripts, never the oracle."""

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
import numpy as np
from scipy.special import softmax

from . import lesson_rule as rule, lesson_bit as bit, scope_teacher as h

D=128
EXAMPLES=128
N=16
BITS=64
ROWS=256
GEN=6
SCALE=12
ARMS=("live","frozen","first","half","half0","top","random","full","reuse")
FORK=(3,5,6)
MODES={"strong":0.,"blind":.04}
BINARY=((np.arange(N)[None]>>np.arange(4)[:,None])&1).astype(bool)


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def binary(y,c,eps):
    return BINARY[:,y].T^(c[:,:4]<eps)


def school(panel,b,eps):
    ref,x,y,c=(a[:b] for a in panel)
    answers=binary(y,c,eps)
    j=answers@(1<<np.arange(4))
    return (x,ref[np.arange(b),j]),j,ref


@dataclass(frozen=True)
class Probe:
    rows: np.ndarray
    sets: np.ndarray

    def read(self,y,c,eps):
        hits=np.take_along_axis(self.sets,y[self.rows,None,None],axis=-1)[:,:,0]
        answers=hits^(c[self.rows,:hits.shape[1]]<eps)
        if answers.size!=BITS or len(np.unique(self.rows))!=len(self.rows):
            raise ValueError("wrong SQL budget")
        return answers

    def log(self,answers):
        mask=self.sets@(1<<np.arange(N))
        return dict(rows=self.rows.tolist(),sets=mask.tolist(),bits=answers.astype(int).tolist())


def likelihood(sets,answers,eps):
    bad=(sets!=answers[:,:,None]).sum(1)
    if eps==0:
        return np.where(bad==0,0.,-np.inf)
    return bad*np.log(eps)+(sets.shape[1]-bad)*np.log1p(-eps)


def distribution(data,w):
    return softmax(rule.predict(data,w).astype(float)*SCALE,axis=1)


def choose(data,w,g,eps,key,arm):
    if arm=="full":
        i=np.arange(BITS//4)
        return Probe(i,np.broadcast_to(BINARY,(len(i),4,N)))
    if arm=="random":
        rng=np.random.default_rng(h.task.seed("random-tests",key))
        mask=rng.integers(1,(1<<N)-1,size=(BITS,1,1))
        return Probe(np.arange(BITS),((mask>>np.arange(N))&1).astype(bool))
    p=distribution(data,w)
    if arm in ("half","half0","top"):
        i=np.arange(BITS) if arm=="top" else np.argsort(abs(p.max(1)-.5))[:BITS]
        sets=np.eye(N,dtype=bool)[p[i].argmax(1)]
    elif arm in ("frozen","first","live"):
        _,direction=bit.principal(p,g)
        cuts,value=bit.leading(p,bit.weighted(p,g),eps,direction)
        i=np.argsort(-value)[:BITS]
        sets=cuts[i]
    else:
        raise ValueError("unknown question policy")
    return Probe(i,sets[:,None])


def read(data,probe,answers,eps):
    return tuple(x[probe.rows] for x in data),likelihood(probe.sets,answers,eps)


def gradient(batch,w):
    data,obs=batch
    z=rule.predict(data,w).astype(float)*SCALE
    return rule.backward(data,softmax(z,axis=1)-softmax(z+obs,axis=1))*SCALE


def improve(w,memory,steps=4,step=.5):
    w=w.copy()
    for _ in range(steps):
        grad=sum(gradient(batch,w) for batch in memory)
        w-=step*grad/np.linalg.norm(grad)
    if not np.isfinite(w).all():
        raise ArithmeticError("nonfinite update")
    return w


@dataclass(frozen=True)
class Room:
    key: tuple
    practice: tuple
    names: tuple

    def prepare(self,arm,basis,eps):
        n=EXAMPLES+(BITS//4 if arm=="reuse" else 0)
        (x,b),j,ref=school(self.practice,n,eps)
        if arm=="reuse":
            # Four bits each. Buy 16 extra pairs, use the last 64 as full lessons.
            data=rule.design(basis,(x[:n-BITS],b[:n-BITS]),x[n-BITS:n],ref[n-BITS:n])
            answers=BINARY[:,j[n-BITS:n]].T
            return (data,likelihood(BINARY[None],answers,eps)),dict(book=j.tolist())
        r,new,_,_=self.names
        data=rule.design(basis,(x,b),new,r)
        g=rule.gram(data) if arm in ("live","frozen","first") else None
        return data,g,j.tolist()

    def acquire(self,arm,data,g,w,eps):
        probe=choose(data,w,g,eps,self.key,arm)
        answers=probe.read(*self.names[2:],eps)
        return read(data,probe,answers,eps),probe.log(answers)


def classroom(key,g):
    folds=[(g+i)%4 for i in range(4)]
    index=key,g
    return Room(index,h.public(("practice",index),folds[:2],EXAMPLES+BITS//4),
                h.public(("ask",index),folds[2:],ROWS))


def initial():
    return np.zeros((D,D),np.float32)


def train(rooms,basis,eps,arm):
    """Fork only the questions, at an identical parent and an identical replay buffer."""
    start=perf_counter()
    path=[initial()]
    swaps={}
    log=[]
    replay=[]
    for generation,room in enumerate(rooms,1):
        if arm=="reuse":
            lesson,trace=room.prepare(arm,basis,eps)
        else:
            data,g,book=room.prepare(arm,basis,eps)
            idx={"frozen":0,"first":min(1,generation-1),"half0":0}.get(arm,-1)
            lesson,trace=room.acquire(arm,data,g,path[idx],eps)
            trace["book"]=book
        replay.append(lesson)
        path.append(improve(path[-1],replay))
        trace["hash"]=digest(path[-1])
        log.append(trace)
    elapsed=perf_counter()-start
    if arm=="frozen":
        swaps["offline"]=improve(initial(),replay,14,12/14)
        swaps["long"]=improve(initial(),replay,24)
    if arm=="live":
        for t in FORK:
            room=rooms[t-1]
            data,g,_=room.prepare(arm,basis,eps)
            for name,idx in (("zero",0),("one",1),("lag",t-2)):
                if t==3 and name=="lag":
                    continue
                lesson,trial=room.acquire(arm,data,g,path[idx],eps)
                k=name+str(t)
                swaps[k]=improve(path[t-1],[*replay[:t-1],lesson])
                log[t-1][name]=dict(**trial,hash=digest(swaps[k]))
    return path,swaps,dict(log=log,seconds=elapsed)
