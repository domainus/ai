"""Exhaustive finite check of mandatory choices and proof lifting. Public, no fit."""

from itertools import product
import json

import numpy as np

from . import fence as f, xor as x, xor_law as law

FORK=(2,14,6,11)
DELAY=(12,13,11,3)


def instance(m):
    return np.array([list(FORK)+[a<<(4*j+4) for j in range(m) for a in DELAY]],np.uint32)


def family(m):
    a=instance(m)
    t=9+8*m
    counts={}
    for mode,table in (("cut",0),("lift",0),("cut",8192),("lift",8192)):
        r=f.prove(a,t,100000,mode,cache=table)
        assert r.status[0]==1 and x.check(a[0],t,x.program(a.shape[1],r.paths[0]))
        counts[mode+("_cache" if table else "")]=int(r.visits[0])
    assert counts["cut"]==15*2**m+9+8*m and counts["lift"]==24+9*m
    assert counts["cut_cache"]>=2**m
    return counts


def universe(n):
    """Use rectangle ranks, then try every adjacent gate without a cut heuristic."""
    states=[v for v in product(range(1,2**n),repeat=n) if law.rank(v)==n]
    h=np.array(list(map(law.cost,states)))
    ident={v:j for j,v in enumerate(states)}
    rows=np.array(states,np.uint32)
    neighbors=np.empty((len(rows),4*n),int)
    neighbors.fill(-1)
    for q,v in enumerate(states):
        for (side,i,j),other in law.neighbors(v):
            neighbors[q,2*n*side+2*i+int(j>i)]=ident[other]
    drop=(neighbors>=0)&(h[neighbors]==h[:,None]-1)
    won=h==0
    for t in range(1,n*(n-1)+1):
        won|=(h==t)&(drop&won[neighbors]).any(1)
    bits=np.uint64(1)<<np.arange(2*n,dtype=np.uint64)

    def codes(mask):
        return mask.reshape(len(rows),2,2*n).astype(np.uint64)@bits

    return rows,h,neighbors,won,codes(drop),codes(drop&won[neighbors])


def exact(n):
    a,h,next_,won,drops,good=universe(n)
    cuts,count=f.fences(a)
    active=np.arange(2*n)<count[:,None]
    assert np.array_equal(count>0,h>0)
    r,j=np.nonzero(active)
    side=cuts[r,j,0]
    moves=cuts[r,j,3]
    assert (moves&~drops[r,side]==0).all()
    assert ((moves&good[r,side]!=0)|~won[r]).all()
    degree=np.where(active,np.bitwise_count(cuts[:,:,3]),255).min(1)
    reads=np.zeros((len(a),2),np.uint64)
    for t in sorted(set(h)-{0}):
        ix=h==t
        v=a[ix]
        for mode in ("cut","lift"):
            ans=f.prove(v,t,100000,mode,cache=2048 if mode=="lift" else 0)
            assert np.array_equal(ans.status,2*won[ix].astype(int)-1)
            for q in np.flatnonzero(ans.status>0):
                assert x.check(v[q],t,x.program(n,ans.paths[q]))
            if mode=="lift":
                reads[ix]=ans.reads
    local=lift=0
    for gate in range(4*n):
        s,k=divmod(gate,2*n)
        if k in (0,2*n-1):
            continue
        # Even rises and level moves outside the read set must preserve the evidence.
        v,q=np.nonzero(active&((cuts[:,:,4+s]>>k)&1==0))
        to=next_[v,gate]
        assert (((cuts[v,q,None]==cuts[to]).all(-1)&active[to]).any(1)).all()
        local+=len(v)
        ix=~won&((reads[:,s]>>k)&1==0)
        assert not won[next_[ix,gate]].any()
        lift+=int(ix.sum())
    return dict(states=len(a),tight=int(won.sum()),forced_tight=int(((degree==1)&won).sum()),
                immediate=int((degree==0).sum()),cuts=len(r),outside=local,lifts=lift)


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    out=dict(groups={n:exact(n) for n in range(2,5)},family=[family(m) for m in range(8)])
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
