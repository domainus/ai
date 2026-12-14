"""A metric on descriptions, changed only by recovered correspondences."""

from hashlib import sha256
import json
import numpy as np
from scipy.linalg import solve_triangular

from . import scope_task as task

enc=task.enc


def features(slot,shrink=2.):
    """Whiten using the training vocabulary without any correspondence labels."""
    data=np.load(enc.STORE/"qwen.npy",mmap_mode="r")
    if slot==1 or not 0<=slot<data.shape[1] or not shrink>0:
        raise ValueError("feature options")
    x=data[:,slot].astype(np.float32)
    ids=(task.split()[:4].reshape(-1,1)*enc.ALIASES+np.arange(enc.ALIASES)).ravel()
    x-=x[ids].mean(0)
    x/=np.maximum(1.e-6,np.linalg.norm(x,axis=1,keepdims=True))
    v=x[ids]
    cov=v.T@v
    cov.flat[::cov.shape[0]+1]+=shrink
    g=solve_triangular(np.linalg.cholesky(cov),x.T,lower=True).T
    g/=np.linalg.norm(g,axis=1,keepdims=True)
    shuffled=g[np.argsort(task.storage())]
    return shuffled@shuffled.T


def check():
    rec=json.loads(enc.RECEIPT.read_bytes())
    if (rec["artifacts"]["qwen.npy"]!=enc.digest(enc.STORE/"qwen.npy") or
            rec["labels"]!=sha256(json.dumps(enc.names()).encode()).hexdigest()):
        raise ValueError("feature provenance")


def links(records):
    return np.asarray(records,dtype=np.int32).reshape(-1,2)


def metric(kernel,lessons,scale,cosine=False):
    """Symmetric retrieval over cross pairs. Return a scorer of individual rows."""
    a,b=links(lessons).T
    if cosine and len(a):
        diag=1+scale*.5*((kernel[:,a]**2).sum(1)+(kernel[:,b]**2).sum(1))
        factor=diag**(-.5)

    def score(ref,new):
        z=kernel[new[...,None],ref if new.ndim==1 else ref[:,None,:]]
        if not len(a):
            return z
        left=kernel[new[...,None],a]
        right=kernel[new[...,None],b]
        if new.ndim==1:
            left=left[:,None,:]
            right=right[:,None,:]
        change=(left@kernel[ref[...,None],b].swapaxes(-1,-2)+
                right@kernel[ref[...,None],a].swapaxes(-1,-2))
        if new.ndim==1:
            change=change[:,0,:]
        x=z+scale*.5*change
        if cosine:
            x=x*factor[new[...,None]]*factor[ref if new.ndim==1 else ref[:,None,:]]
        return x
    return score


def benefit(kernel,lessons,ref,new):
    """Slope at zero of total alignment on previous pairs after adding one lesson."""
    a,b=links(lessons).T
    if not len(a):
        return np.zeros(ref.shape)
    cross=metric(kernel,lessons,1.)(ref,new)-kernel[new[:,None],ref]
    def drop(items):
        coeff=kernel[a,b]
        return ((kernel[items[...,None],a]**2+kernel[items[...,None],b]**2)@coeff)/4.
    return cross-drop(new)[:,None]-drop(ref)
