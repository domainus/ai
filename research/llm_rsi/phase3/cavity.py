"""Approximate word marginals, using leave-one-reference-out messages."""
import numpy as np

from .nomination import P


def softmax(logits,axis):
    w = np.exp(logits-logits.max(axis=axis,keepdims=True))
    return w/w.sum(axis=axis,keepdims=True)


def excluded_product(v):
    pre = np.ones_like(v)
    post = np.ones_like(v)
    pre[:,1:] = np.cumprod(v[:,:-1],axis=1)
    post[:,:-1] = np.cumprod(v[:,:0:-1],axis=1)[:,::-1]
    return pre*post


def propagate(bits,h=.5,p=P,steps=4):
    if (bits.ndim!=4 or bits.dtype!=np.bool_ or min(bits.shape)<1 or not 0<h<1
            or not 0<p<1 or type(steps) is not int or steps<1):
        raise ValueError("invalid cavity model")
    gamma = h/((1-h)*p**bits.shape[1])
    evidence = bits.mean(axis=2)
    for step in range(steps):
        price = np.log1p(gamma*excluded_product(evidence))
        vote = bits*price[:,:,None,:]
        score = vote.sum(-1)
        if step<steps-1:
            peers = softmax(score[:,:,:,None]-vote,2)
            evidence = (peers*bits).sum(axis=2)
    return softmax(score,2)
