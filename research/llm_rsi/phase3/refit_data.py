"""Public SQL transcripts. No role indices enter the matcher."""

import numpy as np
from scipy.special import logsumexp

from . import carry_rule as r, refit as f


def sample(vectors, key, size, folds, eps):
    s,y = r.school(key,folds,8,size)
    obs, replies = r.answers(y,key,eps)
    x,z = r.scores(np.eye(vectors.shape[1]),s,vectors)
    # The largest possible total tie term is 1/2. A single bit mismatch costs >3 in Blind.
    tie = logsumexp(12*(x[:,:,None,:]+z[:,None,:,:]),axis=-1)
    tie /= 16*max(1.,float(np.abs(tie).max()))
    estimate = r.task.decode(np.maximum(obs,-1.e6)+tie)
    aligned = np.take_along_axis(s.z,estimate,axis=1)
    new,old = np.stack([s.x,aligned],-1),np.stack([s.a,s.b],-1)
    return vectors[new],vectors[old],(new,old,estimate,y,replies)


def start(x, y):
    return r.task.decode(f.pair_scores(x,y,np.eye(x.shape[-1])))


def actual(book):
    """Evaluator only. The two latent orders agree when the SQL alignment is right."""
    new,old,t,y,_=book
    role=np.argsort(r.task.storage())//r.task.enc.ALIASES
    matches=role[new][:,:,None,:]==role[old][:,None,:,:]
    if not (matches.sum(axis=2)==1).all():
        raise ArithmeticError("roles not unique")
    truth=matches.argmax(axis=2)
    assert np.array_equal(truth[:,:,0]==truth[:,:,1],t==y)
    return truth
