import numpy as np
import pytest

from research.llm_rsi.phase3 import fence as f, fence_check as check, xor as x


def test_mandatory_cuts_and_lift_small():
    assert check.exact(3)==dict(states=168,tight=123,forced_tight=90,immediate=25,
                                cuts=338,outside=96,lifts=0)


def test_lift_ignores_distinct_distractors():
    assert check.family(7)==dict(cut=1985,lift=87,cut_cache=1857,lift_cache=86)
    a=check.instance(2)
    x.step(a,np.array([4]))
    b=f.prove(a,24,16)
    assert b.status[0]==-1 and b.jumps[0]==2
    assert (b.reads[0]==510).all()
    assert f.prove(a,24,15).status[0]==0
    assert f.prove(a,24,16,"cut").status[0]==0


def test_outside_edits_keep_observations():
    rng=np.random.default_rng(333)
    for n in (6,11,32):
        a=x.tight(333,n,n*3,64)
        cs,count=f.fences(a)
        q=np.arange(len(a))
        cut=cs[q,(rng.random(len(a))*count).astype(int)]
        seen=0
        for _ in range(10):
            m=rng.integers(1,2*n-1,len(a))+rng.integers(2,size=len(a))*2*n
            s,k=divmod(m,2*n)
            outside=(cut[q,4+s]>>k.astype(np.uint64))&1==0
            changed=a.copy()
            x.step(changed,m)
            a[outside]=changed[outside]
            seen+=outside.sum()
        new,count=f.fences(a)
        assert seen>0
        assert (((new==cut[:,None]).all(2)&(np.arange(2*n)<count[:,None])).any(1)).all()


def test_search_controls():
    a=x.tight(999,8,16,24)
    keys=np.arange(len(a),dtype=np.uint64)
    for mode in f.MODES:
        r=f.prove(a,16,1024,mode,keys=keys,w=x.rule(),cache=256)
        assert (r.status>=0).all() and (r.status==1).any()
        assert (r.visits<=1024).all()
        for j in np.flatnonzero(r.status):
            assert x.check(a[j],16,x.program(8,r.paths[j]))
    with pytest.raises(ValueError):
        f.prove(a,15,128)
    with pytest.raises(ValueError):
        f.prove(a,16,128,w=x.rule())
    with pytest.raises(ValueError):
        f.fences([[1,1]])
