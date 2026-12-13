"""Inferring a change of coordinates from successful public calibration searches."""
import numpy as np

from . import network as net

D, SITES, WIDTH, CAP = 64, 18, 24, 256
RHO = .25
SINE = np.sqrt(1-RHO**2)
DENSITY = .9*WIDTH**(-2/(SITES-1))


def unit(x):
    length = np.linalg.norm(x,axis=-1,keepdims=True)
    if not (np.isfinite(length)&(length>0)).all():
        raise ValueError("invalid direction")
    return x/length


def world(rng,d=D):
    """Row vectors act on the right. Draw the paired planes without a fixed orientation."""
    if d<2 or d%2:
        raise ValueError("need even dimension")
    q,r = np.linalg.qr(rng.standard_normal((d,d)))
    q *= np.where(np.diag(r)<0,-1.,1.)
    a,b = q[:,::2],q[:,1::2]
    return RHO*np.eye(d)+SINE*(a@b.T-b@a.T)


class Paired:
    """Retain the action of the skew map only on planes fixed by *exact* pairs."""

    def __init__(self,d=D):
        self.axes = np.empty((0,d))
        self.turn = np.zeros((d,d))

    @property
    def pairs(self):
        return len(self.axes)//2

    def project(self,u):
        return self.axes.T@(self.axes@u)

    def fit(self,x,y):
        if x.ndim!=2 or y.shape!=x.shape or x.shape[1]!=len(self.turn):
            raise ValueError("bad pair shape")
        for u,v in zip(x,y,strict=True):
            if len(self.axes)==len(self.turn):
                break
            a,b = u,(v-RHO*u)/SINE
            for _ in range(2):
                a = a-self.project(a)
                b = b-self.project(b)
            if np.linalg.norm(a)<1e-10:
                continue
            a = unit(a)
            b = unit(b-a*(a@b))
            self.axes = np.vstack((self.axes,a,b))
            self.turn += np.outer(a,b)-np.outer(b,a)
        if not np.allclose(RHO*x+SINE*(x@self.turn),y,atol=1e-8,rtol=0):
            raise ValueError("inexact or inconsistent feedback")

    def predict(self,x):
        return unit(RHO*x+SINE*(x@self.turn))


def search(board,score,budget=CAP):
    n,k,m,_ = board.shape
    if score.shape!=(n,k,m) or not np.isfinite(score).all():
        raise ValueError("bad score")
    order = np.argsort(-score,axis=-1,kind="stable")[:,None]
    path,steps = net.solve(board,order,np.zeros((n,1,k),np.int32),budget)
    return path[:,0],steps[:,0]


def projected(rng,n):
    """Scalar scores in the calibration plane only, independent of the world."""
    a,b = rng.standard_normal((2,n,SITES,WIDTH))
    truth = a.argmax(-1)
    return net.draw(rng,truth,WIDTH,DENSITY),truth,a,b


def cutoffs(problem,bits=12):
    """Smallest cosine that recovers the preferred assignment, to one grid cell."""
    board,truth,a,b = problem
    n = len(a)
    top = 1<<bits
    low,high = np.full(n,-1),np.full(n,top)
    for _ in range(bits+1):
        mid = np.maximum(0,(low+high)//2)
        x = mid[:,None,None]/top
        out,_ = search(board,x*a+np.sqrt(1-x*x)*b)
        success = (out==truth).all(-1)
        high = np.where(success,mid,high)
        low = np.where(success,low,mid)
    if not (high-low==1).all() or (high<0).any():
        raise ArithmeticError("bad search bracket")
    return high
