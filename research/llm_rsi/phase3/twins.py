"""Independent, ephemeral solvers for two streams sharing one new calibration law."""
from dataclasses import dataclass

import numpy as np

from . import frame, network
from .domain import seed

D, K, M, N, WAVES = 40, 16, 16, 32, 6
P = 1.015*M**(-2/(K-1))
SINE = float(frame.SINE)
LEVELS = "ABCDEFGH"
GAIN = "123456789"
BETA = (0.,.2,.4,.65,1.,1.5,2.25,3.)
BASIC = "C4"*4
ZERO = dict(code=BASIC,weight=[1.,1.,0.,0.])
FIXED = dict(code=BASIC,weight=[1.,1.,.4,.4])


@dataclass(frozen=True)
class Practice:
    x: np.ndarray
    field: np.ndarray
    board: np.ndarray
    edges: np.ndarray


@dataclass(frozen=True)
class Evidence:
    inputs: Practice
    scores: np.ndarray
    clarity: float
    accepted: np.ndarray
    chosen: np.ndarray


def direction(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1e-7)


def law(key):
    q = frame.world(np.random.default_rng(seed("twins-map",key)),D)
    return ((q-frame.RHO*np.eye(D))/frame.SINE).astype(np.float32)


def scoring(z,w):
    return (z@w[...,None]).reshape(len(w),K,M)


def exercise(key,skew,n=N):
    rng = np.random.default_rng(seed("twins-practice",key))
    x = direction(rng.standard_normal((n,D),dtype=np.float32))
    target = frame.RHO*x+SINE*(x@skew)
    z = rng.standard_normal((n,K*M,D),dtype=np.float32)
    truth = scoring(z,target).argmax(-1)
    board = network.draw(rng,truth,M,P)
    edges = ((board[...,None]>>np.arange(M,dtype=np.uint64))&1)
    return Practice(x,z,board,edges.reshape(n,K*M,K*M).astype(np.float32)),truth


def soft(x):
    e = np.exp(x-x.max(-1,keepdims=True))
    return e/e.sum(-1,keepdims=True)


def parse(code):
    if not isinstance(code,str) or len(code)!=8 or set(code[::2])-set(LEVELS) or set(code[1::2])-set(GAIN):
        raise ValueError("need four temperature/gain pairs")
    return [(BETA[LEVELS.index(c)],int(g)/4) for c,g in zip(code[::2],code[1::2],strict=True)]


def signal(ev,code):
    """A bounded program for obtaining evidence from a board, even on timeout."""
    z = ev.inputs
    schedule = parse(code)
    q = soft(schedule[0][0]*ev.scores)
    for beta,gain in schedule:
        votes = (z.edges@q.reshape(len(q),K*M,1)).reshape(q.shape)
        q = soft(beta*ev.scores+(gain/P)*votes)
    delta = q-soft(schedule[-1][0]*ev.scores)
    return direction((delta.reshape(len(q),1,K*M)@z.field)[:,0])


def observe(z,skew):
    """Search without the intended assignment. Use every valid witness as reported."""
    prediction = frame.RHO*z.x+SINE*(z.x@skew)
    score = scoring(z.field,direction(prediction))
    path,cost = frame.search(z.board,score)
    keep = path[:,0]>=0
    i = M*np.arange(K)+path.clip(min=0)
    chosen = z.field[np.arange(len(z.x))[:,None],i]-z.field.reshape(len(z.x),K,M,D).mean(2)
    y = direction(chosen.mean(1))*keep[:,None]
    clarity = float(np.linalg.norm(skew)/D**.5)
    return Evidence(z,score,clarity,keep,y),path,cost


def right(ev,code):
    return np.where(ev.accepted[:,None],ev.chosen,signal(ev,code))


def predictors(ev):
    # The names refer to checkable feasibility, never correctness of the word.
    passed = ev.accepted.astype(np.float32)
    t = min(1.,ev.clarity/.76)
    return np.stack([passed*(1-t),passed*t,(1-passed)*(1-t),(1-passed)*t],axis=1)


def update(s,ev,rule):
    w = np.array(rule["weight"],np.float32)
    if w.shape!=(4,) or not ((w>=0)&(w<=1)).all():
        raise ValueError("invalid evidence weight")
    y = right(ev,rule["code"])
    v = ev.inputs.x.T@(y*(predictors(ev)@w)[:,None])
    return s+(v-v.T)


def readout(s):
    """Soft polar estimate. Both signs of each measured plane get equal weight."""
    u,r,v = np.linalg.svd(s,full_matrices=False)
    a = (u*(.76*r/np.sqrt(r*r+.15)))@v
    return .5*(a-a.T)


def solve(rule,stream,record=False):
    s = np.zeros((D,D),np.float32)
    states,counts = [],[]
    for z,truth in stream:
        ev,path,cost = observe(z,readout(s))
        s = update(s,ev,rule)
        if record:
            states.append(ev)
        # Diagnostic only, after the learner has consumed its observation.
        counts.append([int(ev.accepted.sum()),int((path==truth).all(1).sum()),int(cost.sum())])
    return readout(s),states,counts


def school(key,j,side,n=N):
    return [exercise((key,side,g),j,n) for g in range(WAVES)]
