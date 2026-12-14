"""Exact Gaussian 29-choice experiment in 32 local row coordinates."""

import numpy as np
from scipy.special import softmax

from . import tied as t


def menu(n=8, r=2):
    """Columns represent x then y. Row blocks represent sum and difference."""
    i, j = np.triu_indices(n,1)
    idx = np.arange(1,len(i)+1)
    vertices = np.tile(np.arange(n),(len(i)+1,1))
    vertices[idx,i], vertices[idx,j] = j,i
    size = n*r
    perm = np.column_stack([np.tile(np.arange(size),(len(vertices),1)),
                            size+(r*vertices[:,:,None]+np.arange(r)).reshape(len(vertices),-1)])
    a = np.kron((np.eye(n)[i]-np.eye(n)[j])/2,np.eye(r)).reshape(-1,r,size)
    b = np.concatenate([np.concatenate([a,a],-1),np.concatenate([a,-a],-1)],1)
    return np.concatenate([np.zeros_like(b[:1]),b]),perm


def posterior(h, hidden, m, rho, n=8, r=2):
    """h is the 2nr by 2nr corner of the whitened row projector at truth."""
    moves,perms = menu(n,r)
    g = np.array([[1.,0.],[rho,np.sqrt(1-rho**2)]])
    l = np.kron(g,np.eye(n*r))
    gram = (2/(1-rho**2))*l@h@l.T
    signs = rho*np.repeat([1.,-1.],r)
    # Shift the inverse to the presented order. The zero move is literal identity.
    a = moves[hidden]
    u = a@gram
    den = np.diag(1/signs)+u@a.swapaxes(-1,-2)
    base = gram-u.swapaxes(-1,-2)@np.linalg.solve(den,u)
    loc = perms[hidden]
    base = base[np.arange(len(loc))[:,None,None],loc[:,:,None],loc[:,None,:]]
    tables = moves@base[:,None]@moves.swapaxes(-1,-2)
    odds = -m/2*t.det_ratio(tables,signs)
    return softmax(odds,axis=-1)


def simulate(b,d,rho,count,key):
    """Known rho. A uniform corruption in one company only."""
    rng = np.random.default_rng(key)
    m = 32*b
    if m<=d:
        return 1/29,1/29,0.
    scores=[]
    for i in range(0,count,64):
        size = min(count-i,64)
        hidden = rng.integers(29,size=size)
        q=np.linalg.qr(rng.normal(size=(size,m,32)))[0]
        h=q[:,:d].swapaxes(-1,-2)@q[:,:d]
        p=posterior(h,hidden,m,rho)
        scores.append(np.column_stack([p.max(1),p.argmax(1)==hidden]))
    conf,hit=np.concatenate(scores).T
    return float(conf.mean()),float(hit.mean()),float(np.std(conf-hit,ddof=1)/np.sqrt(count))
