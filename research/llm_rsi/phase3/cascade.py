"""40A. An executable sequence of graph checks for proposing SQL practice pairs."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from . import circuit, glossary

s = glossary.s
NEIGHBORS, LESSONS = 16, 4096


def normal(x):
    return (x-x.mean(0))/(x.std(0)+1.e-6)


@dataclass(frozen=True)
class Menu:
    room: glossary.Panel
    origin: np.ndarray
    left: np.ndarray
    right: np.ndarray
    types: np.ndarray
    diff: np.ndarray
    static: np.ndarray
    start: np.ndarray


def menu(room, origin, width=NEIGHBORS):
    z = room.z
    n = len(z)
    if not 1<=width<n:
        raise ValueError("need distinct neighbors")
    word = s.head(z,origin,np.arange(n))
    raw, ctx = room.overlap,room.base
    proposal = word-.9*raw+.45*ctx

    def best(x):
        x = x.copy()
        np.fill_diagonal(x,-np.inf)
        return np.argsort(-x,kind="stable")[:,:width]

    others = np.hstack([best(x) for x in (word-raw,word,proposal,word-.75*raw-.6*ctx)])
    rows = np.arange(n)[:,None]
    keys = np.minimum(rows,others)*n+np.maximum(rows,others)
    a,b = divmod(np.unique(keys),n)
    codes = circuit.encode(z)
    typ = {}
    labels = np.array([typ.setdefault(codes[i]^codes[j],len(typ)) for i,j in zip(a,b)])
    u,v = z[a],z[b]
    common = u*v
    l,r = u-common,v-common
    m,k = l.sum(1),r.sum(1)
    def scale(x):
        return x/np.sqrt(np.maximum(.1,(x@origin*x).sum(1,keepdims=True)))
    sem = (scale(l)@origin*scale(r)).sum(1)
    base = proposal[a,b]
    static = np.c_[word[a,b],raw[a,b],ctx[a,b],m+k,abs(m-k),sem,np.minimum(m,k),
                   np.minimum(u.sum(1),v.sum(1)),m*k==0,common.sum(1),
                   np.log(np.bincount(labels)[labels]),base]
    return Menu(room,origin,a,b,labels,u-v,normal(static),2.*normal(base)-.25)


def paths(m,p):
    """Count weighted triangles and other instances of the same binary substitution."""
    a,b = m.left,m.right
    matrix = np.zeros((len(m.room.z),)*2)
    matrix[a,b] = matrix[b,a] = p
    joint = (matrix @ matrix.T)[a,b]
    degree = matrix.sum(1)
    lo = np.minimum(degree[a],degree[b])-p
    hi = np.maximum(degree[a],degree[b])-p
    total = np.maximum(0.,np.bincount(m.types,p)[m.types]-p)
    return np.c_[joint,np.sqrt(joint),lo,hi,np.log1p(total),total/np.bincount(m.types)[m.types]]


def geometry(m,p):
    """Fit all conjectures. Also recover each energy after removing its own row."""
    a,b = m.left,m.right
    z = m.room.z
    h = glossary.glossary(m.origin,m.diff*p[:,None]**2)
    projected = z@h
    norm = (projected*z).sum(1)
    raw = (projected[a]*z[b]).sum(1)
    cos = raw/np.sqrt(np.maximum(.1,norm[a])*np.maximum(.1,norm[b]))
    dist = norm[a]+norm[b]-2*raw
    denominator = 1-4*p**4*dist
    if np.min(denominator)<=0:
        raise ArithmeticError("invalid deletion")
    return np.c_[cos,dist,dist/denominator]


def inspect(m,z):
    if z.shape!=m.start.shape or not np.isfinite(z).all():
        raise ValueError("checker shape")
    p = expit(z)
    x = m.room.x
    high = z>np.percentile(z,80)
    ctx = s.train(x,m.left[high],m.right[high])
    learned = s.head(x,ctx,np.arange(len(x)))[m.left,m.right]
    features = np.c_[z,p,paths(m,p),geometry(m,p),learned]
    return np.c_[np.ones(len(p)),m.static,np.clip(normal(features),-5.,5.)]


def propose(m,program):
    z = m.start
    for w in program:
        z = inspect(m,z)@w
    return z


def teach(m,z,size=LESSONS):
    """No collision replies. The learner receives only these positive examples."""
    if size>len(z) or size<=0:
        raise ValueError("lesson count")
    indices = np.argsort(-z,kind="stable")[:size]
    h = glossary.glossary(m.origin,m.diff[indices])
    ctx = s.train(m.room.x,m.left[indices],m.right[indices])
    return glossary.Rule(h,ctx),indices
