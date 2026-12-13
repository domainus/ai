"""The same bounded population optimizer edits solver priorities and its own mix."""

from dataclasses import dataclass
import json

import numpy as np

from .breed_menu import OPS, OUT, SIZES


def instruction(block):
    if len(block)!=4 or block[0] not in OPS or any(d not in SIZES for d in block[1:]):
        raise ValueError("unknown operation")
    a,b,c = [SIZES.index(x) for x in block[1:]]
    return [*(float(op==block[0]) for op in OPS),2.**(a-3),(.25,.5,1.,1.5,2.)[b],c/5]


def compile_rule(code):
    if len(code)!=13 or not code.endswith("|"):
        raise ValueError("optimizer format")
    return np.array([instruction(code[j:j+4]) for j in range(0,12,4)])


def menus():
    data = json.loads(OUT.read_bytes())
    return [np.stack(list(map(compile_rule,data["panels"][name]["raw"])))
            for name in ("self","external")]


def mixture(theta,book):
    """book has shape (programs,3,9). The last three fields are radius, step, memory."""
    weight = np.exp(theta-theta.max(axis=-1,keepdims=True))
    weight /= weight.sum(axis=-1,keepdims=True)
    return (weight@book.reshape(len(book),-1)).reshape(theta.shape[:-1]+book.shape[1:])


def static(word):
    return compile_rule(word*3+"|")


def normalize(x):
    rms = np.sqrt((x*x).mean(-1,keepdims=True))
    return np.divide(x,rms,out=np.zeros_like(x),where=rms>1e-12)


def priorities(scores):
    """Pair coefficients. Column zero is the reference, then all plus, then all minus."""
    s = scores[:,1:]
    q = s.shape[1]//2
    if q<2 or q%2 or scores.shape[1]!=2*q+1:
        raise ValueError("need complete groups of four")
    def delta(a):
        return a[:,:q]-a[:,q:]
    def top(k):
        threshold = np.partition(s,-k,axis=1)[:,[-k]]
        better = s>threshold
        tied = s==threshold
        return better+tied*((k-better.sum(1,keepdims=True))/tied.sum(1,keepdims=True))
    # Number below plus half the ties. Ranks with equal scores get equal influence.
    rank = np.zeros_like(s,dtype=float)
    for j in range(s.shape[1]):
        rank += (s>s[:,j,None])+.5*(s==s[:,j,None])
    return np.stack([delta(s),delta(np.maximum(0,s-scores[:,:1])),
                     delta(rank),delta(top(1)),delta(top(q//2)),np.sign(delta(s))],1)


@dataclass(frozen=True)
class Point:
    x: np.ndarray
    velocity: np.ndarray
    stall: np.ndarray


def initial(x):
    return Point(x,np.zeros_like(x),np.zeros(len(x),bool))


def propose(state,operator,noise,late):
    """Every row receives the same number of directions, with paired signs."""
    phase = np.where(state.stall,2,int(late))
    controls = operator[np.arange(len(state.x)),phase]
    step = controls[:,None,-3,None]*noise
    x = state.x[:,None,:]
    return controls,np.concatenate([x,x+step,x-step],axis=1)


def fit(state,controls,noise,scores):
    if not np.isfinite(scores).all():
        raise ArithmeticError("bad fitness")
    coefficient = priorities(scores)
    vectors = normalize(coefficient@noise)
    direction = (controls[:,:len(OPS),None]*vectors).sum(axis=1)
    mu = controls[:,[-1]]
    velocity = state.velocity*mu+(1-mu)*direction
    new = state.x+controls[:,[-3]]*controls[:,[-2]]*velocity
    return Point(new,velocity,scores[:,1:].max(1)<=scores[:,0])


def rebase(update,x):
    return Point(x,update.velocity,update.stall)
