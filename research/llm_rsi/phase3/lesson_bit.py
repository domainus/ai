"""Binary SQL questions about a pupil. Compare scalar, spectral and full-vector designs."""

from functools import lru_cache
import numpy as np


def offset(eps):
    if not 0<=eps<.5:
        raise ValueError("invertible bit channel required")
    return eps*(1-eps)/(1-2*eps)**2


def weighted(p,g):
    """Gram of the probability derivatives. The common temperature is omitted."""
    t=np.eye(p.shape[1])[None]*p[:,None]-p[:,:,None]*p[:,None,:]
    a=t@g@t
    return (a+a.swapaxes(1,2))*.5


def value(s,mass,eps):
    denom=mass*(1-mass)+offset(eps)
    return np.divide(s,denom,out=np.zeros_like(s),where=denom>0)


def leading(p,a,eps,direction=None):
    """Compare singletons and cuts along a given or Euclidean principal direction."""
    b,n=p.shape
    eig=np.linalg.eigh(a)[1][:,:,-1] if direction is None else direction
    order=np.argsort(np.argsort(eig,axis=1),axis=1)
    cuts=np.concatenate([np.broadcast_to(np.eye(n,dtype=bool),(b,n,n)),
                         order[:,None,:]<np.arange(1,n)[None,:,None]],axis=1)
    return best(cuts,p,a,eps)


def principal(p,g):
    """Model information ceiling from observing the complete column."""
    w=np.eye(p.shape[1])[None]-p[:,None]
    r=np.sqrt(p[...,None])*w
    vals,vec=np.linalg.eigh(r@g@r.swapaxes(1,2))
    return vals[:,-1],vec[:,:,-1]/np.sqrt(p)


def sharpness(p,direction,eps):
    """Tight scalar factor for fixed masses in a given order and extremal scores."""
    sorted_p=np.take_along_axis(p,np.argsort(direction,axis=1),axis=1)
    left=sorted_p.cumsum(1)[:,:-1]
    right=sorted_p[:,::-1].cumsum(1)[:,:-1][:,::-1]
    w=np.sqrt(left*right+offset(eps))
    slopes=-np.diff(np.pad(w,((0,0),(1,1))),axis=1)/sorted_p
    return 1/(sorted_p*slopes**2).sum(1),slopes


def best(cuts,p,a,eps):
    mass=(cuts*p[:,None]).sum(-1)
    vol=(cuts*(cuts@a)).sum(-1)
    scores=value(vol,mass,eps)
    ids=np.arange(len(p)),scores.argmax(1)
    return cuts[ids],scores[ids]


def scalar(p,z,eps):
    order=np.argsort(np.argsort(z,axis=1),axis=1)
    cuts=order[:,None,:]<np.arange(1,p.shape[1])[None,:,None]
    u=p*(z-(z*p).sum(1,keepdims=True))
    return best(cuts,p,u[:,:,None]*u[:,None,:],eps)


@lru_cache(maxsize=3)
def all_cuts(n):
    """Exclude the last column to enumerate each nontrivial split once."""
    if not 2<=n<=16:
        raise ValueError("row width")
    mask=((np.arange(1,1<<(n-1))[:,None]>>np.arange(n-1))&1).astype(float)
    i,j=np.triu_indices(n-1)
    return mask,(mask[:,i]*mask[:,j]*(1+(i!=j).astype(float))).T.copy()


def exact(p,a,eps):
    """Vector optimum. Keep one copy of the quadratic terms over all masks."""
    b,n=p.shape
    mask,basis=all_cuts(n)
    vol=a[:,*np.triu_indices(n-1)]@basis
    mass=p[:,:-1]@mask.T
    values=value(vol,mass,eps)
    index=values.argmax(1)
    result=np.zeros((b,n),bool)
    result[:,:-1]=mask[index]
    return result,values[np.arange(b),index]
