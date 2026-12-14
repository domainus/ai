"""A learned update to a pupil's metric. No book means no inherited score."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from . import scope_metric as m


@dataclass(frozen=True)
class Basis:
    k: np.ndarray
    x: np.ndarray


def load(d=128):
    """Compress one fixed contextual representation on unlabelled source aliases only."""
    m.check()
    k=m.features(4)
    count=m.enc.ALIASES
    ids=m.task.storage()[(m.task.split()[:4].reshape(-1,1)*count+np.arange(count)).ravel()]
    val,vec=eigh(k[np.ix_(ids,ids)],subset_by_index=[len(ids)-d,len(ids)-1])
    if val.min()<=0:
        raise ArithmeticError("empty feature direction")
    x=k[:,ids]@(vec/np.sqrt(val))
    return Basis(k,x/np.maximum(1.e-7,np.linalg.norm(x,axis=1,keepdims=True)))


def write(basis,book,update=None):
    """Commit all vectors before the pupil sees any deployment rows."""
    a,b=book
    left,right=basis.x[a],basis.x[b]
    if update is not None:
        left,right=left@update.T,right@update.T
    return a,b,left,right


def design(basis,book,x,r):
    """One row or a square assignment. Training uses undistorted examples."""
    return read(basis,write(basis,book),x,r)


def read(basis,records,x,r):
    k,proj=basis.k,basis.x
    a,b,left,right=records
    def maps(q):
        i,j=k[q[...,None],a],k[q[...,None],b]
        norm=np.sqrt(1+2*np.sum(i*i+j*j,axis=-1))
        return proj[q]/norm[...,None],(i@right+j@left)/norm[...,None],i,j,norm
    y,u,ai,bi,nx=maps(x)
    z,v,aj,bj,nr=maps(r)
    if x.ndim==1:
        raw=k[x[:,None],r]
        base=(raw+2*(ai[:,None,:]*bj+bi[:,None,:]*aj).sum(-1))/(nx[:,None]*nr)
    else:
        raw=k[x[...,None],r[:,None,:]]
        base=(raw+2*(ai@bj.swapaxes(1,2)+bi@aj.swapaxes(1,2)))/(nx[:,:,None]*nr[:,None,:])
    return y,u,z,v,base


def predict(data,w=None):
    y,u,z,v,base=data
    if w is not None:
        y,u=y@w,u@w.T
    if y.ndim==2:
        return base+((y[:,None]*v+u[:,None]*z).sum(-1))
    return base+y@v.swapaxes(1,2)+u@z.swapaxes(1,2)


def gram(data):
    """Frobenius products of the per-column score derivatives with respect to W."""
    y,u,z,v,_=data
    yy=(y**2).sum(-1)
    uu=(u**2).sum(-1)
    yz=(z*y[:,None]).sum(-1)
    uv=(v*u[:,None]).sum(-1)
    g=(yy[:,None,None]*(v@v.swapaxes(1,2))+uu[:,None,None]*(z@z.swapaxes(1,2))+
       yz[:,:,None]*uv[:,None,:]+uv[:,:,None]*yz[:,None,:])
    return g.astype(float)


def backward(data,residual):
    """Sum of child score derivatives weighted by actual path residuals."""
    y,u,z,v,_=data
    return y.T@(residual[...,None]*v).sum(1)+(residual[...,None]*z).sum(1).T@u
