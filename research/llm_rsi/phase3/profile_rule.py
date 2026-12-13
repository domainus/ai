"""Learning an update from the states encountered while estimating a profile direction."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np

from . import dialect_law as law
from .profile_batch import dot, length, unit

BASIS="LHSCPT"
GATES="QXMNDF"
J=3
BPS=6


def features(data, h, p, c, u):
    """Each rule outputs one log weight per worker. Globals never mix schools."""
    a = (u@data.vector[...,None])[...,0]
    self_mean = c/data.den[:,None]
    x = data.project(self_mean)
    cross = data.project(a)
    centered = p-data.b/data.workers
    diagonal = centered*(data.z**2).sum(2)/data.den[:,None]
    basis=np.stack([data.ratio,h,x,cross,centered,diagonal],axis=-1)
    agreement=dot(unit(self_mean),unit(a))
    confidence=dot(p,p)/data.b
    size=length(self_mean)
    strength=length(a)
    shift=length(a-self_mean)
    scale=np.array([(data.workers/data.b)/16]*data.n)
    context=np.stack([confidence,agreement,size,strength,shift,scale],axis=-1)
    return basis,context


def columns(features,program):
    basis,gates=features
    if not program:
        return basis
    rows,cols=zip(*[(BASIS.index(x),GATES.index(y)) for x,y in program],strict=True)
    return np.concatenate([basis, basis[:,:,rows]*gates[:,None,cols]],axis=2)


@dataclass
class Rule:
    program: tuple
    weight: np.ndarray

    def key(self):
        return sha256(("".join(self.program)).encode()+self.weight.astype("<f8").tobytes()).hexdigest()

    def describe(self):
        return dict(program=self.program,weight=self.weight.tolist())

    def __call__(self, feat):
        return np.clip(columns(feat,self.program)@self.weight,-6,6)


def baseline(k):
    if k=="coherent":
        return Rule((), np.array([.25,0.,1.,.5,0.,0.]))
    if k=="local":
        return Rule((), np.array([.25,0.,1.,0.,0.,0.]))
    if k=="row":
        return Rule((),np.array([1.,0.,0.,0.,0.,0.]))
    if k=="bridge":
        return Rule((),np.array([0.,0.,0.,1.,0.,0.]))
    if k=="blend":
        return Rule((),np.array([.5,0.,.75,.75,0.,0.]))
    raise ValueError(k)


def trajectory(data, rule, rotation=None, steps=J):
    h=np.clip(data.ratio,-6,6)
    path=[]
    for _ in range(steps):
        p=data.evidence(h,BPS)
        c=data.summary(p)
        u=data.transfer(c) if rotation is None else rotation
        f=features(data,h,p,c,u)
        path.append(f)
        h=rule(f)
    return h,path


def bridge(data, field):
    c=data.summary(data.evidence(field,BPS))
    return law.partial(data.statistic(c).sum(0))


def examples(data, path, truth, take):
    """All states of a teacher receive a target only for eligible assignments."""
    ideal=data.project(data.from_accepted(truth,take)/data.den[:,None])
    return [(basis[take],context[take],ideal[take]) for basis,context in path]


def fit(code, archive, ridge=.005):
    if not archive or not sum(len(y) for _,_,y in archive):
        return baseline("coherent")
    q=len(code)+len(BASIS)
    gram=np.zeros((q,q))
    rhs=np.zeros(q)
    n=0
    for basis,context,y in archive:
        x=columns((basis,context),code).reshape(-1,q)
        # Equal weight for each task, independent of its number of distractors.
        gram+=(x.T@x)/y.shape[1]
        rhs+=(x.T@y.ravel())/y.shape[1]
        n+=len(y)
    return Rule(code,np.linalg.solve(gram+(n*ridge)*np.eye(q),rhs))
