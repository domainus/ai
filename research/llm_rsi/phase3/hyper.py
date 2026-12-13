"""33A. A coordinate update applied both to new solvers and to its own coefficients."""

from dataclasses import dataclass
from math import sqrt

import numpy as np

from . import curator as c, symmetry
from .domain import seed

BASE = "XA1"
PRIMITIVES = ("XYZ", "ABCDE", "123456")


def population(key, p, active):
    rng = np.random.default_rng(seed("fresh-ratings", key))
    d = np.zeros(p)
    d[rng.choice(p,active,replace=False)] = rng.standard_normal(active)
    return .65+sqrt((1-.65**2)*p)*c.unit(d-d.mean())


def expand(w):
    if c.ACTORS % len(w):
        raise ValueError("source count")
    return np.tile(w, c.ACTORS//len(w))


def collect(key, w, n):
    lab = c.exercises(key, expand(w), n)[0]
    tape, receipt = symmetry.solve(lab,c.START)
    a = tape.data
    return c.Tape(c.Reports(a.left%len(w), a.right%len(w), a.features), tape.target),receipt


def score(tape, w):
    return symmetry.utility(tape,w)


def tangent(x, j):
    """Jacobian of unit directions, shape examples x coordinates x features."""
    u = c.unit(x)[:, None, :]
    return (j-(u*j).sum(2,keepdims=True)*u)/np.linalg.norm(x,axis=1)[:,None,None]


def stats(tape, w, basis=None):
    """Gradient and Gram matrix. Push the optimizer basis through both report slots."""
    a = tape.data
    n = a.size
    cols = len(w) if basis is None else basis.shape[1]
    if not n:
        return np.zeros(cols),np.zeros((cols,cols))
    if basis is None:
        j = np.zeros((n,len(w),a.features.shape[-1]))
        i = np.arange(n)[:, None]
        for x,y in ((a.left,a.right),(a.right,a.left)):
            np.add.at(j,(i,x),w[y,None]*a.features)
    else:
        factors = w[a.left,None]*basis[a.right]+w[a.right,None]*basis[a.left]
        j = factors.swapaxes(1,2)@a.features
    jac = tangent(a.combine(w),j)
    rows = jac.transpose(0,2,1).reshape(-1,cols)
    return rows.T@tape.target.ravel()/n, (rows.T@rows)/n


def normalized(x):
    return sqrt(x.size)*c.unit(x)


def design(terms,g,gram):
    """Return one column per bounded instruction. Applies in either dimension."""
    diag = gram.diagonal()
    d = diag/max(1.e-15,diag.mean())+.01
    signals = dict(X=normalized(g), Y=normalized(g/np.sqrt(d)), Z=normalized(g/d))
    rows = []
    for word in terms:
        if len(word)!=3 or any(a not in b for a,b in zip(word,PRIMITIVES,strict=True)):
            raise ValueError("update instruction")
        kind,gate,size = word
        t = int(size)*.5
        z = signals[kind]
        a = abs(z)
        rows.append(dict(A=z, B=z*np.minimum(a/t,1)**2, C=np.sign(z)*np.maximum(a-t,0),
                         D=t*np.tanh(z/t), E=z*a*a/(t*t+a*a))[gate])
    return np.stack(rows,axis=1)


@dataclass(frozen=True)
class Episode:
    truth: np.ndarray
    features: tuple
    check: c.Tape | None

    def compile(self, terms):
        return Design(self.truth, design(terms,*self.features), self.check)


def episode(key, p=128, active=12, support=10, check=8):
    truth = population(key,p,active)
    train, first = collect((key,"fit"),truth,support)
    held, second = collect((key,"review"),truth,check) if check else (None,None)
    return Episode(truth,stats(train,np.ones(p)),held),dict(active=active, fit=first, review=second)


@dataclass(frozen=True)
class Design:
    truth: np.ndarray
    matrix: np.ndarray
    check: c.Tape | None

    def fit(self, theta):
        return 1+self.matrix@theta

    def utility(self, theta, mode):
        w = self.fit(theta)
        if mode=="strong":
            return float(c.unit(w)@c.unit(self.truth))
        if mode=="blind" and self.check is not None:
            return score(self.check,w)
        raise ValueError("unavailable grade")

    def derivative(self, theta, mode):
        w = self.fit(theta)
        if mode=="strong":
            j = tangent(w[None],self.matrix.T[None])[0]
            return j@c.unit(self.truth),j@j.T
        if mode=="blind" and self.check is not None:
            return stats(self.check,w,self.matrix)
        raise ValueError("unavailable derivative")
