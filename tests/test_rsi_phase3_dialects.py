"""Public generator, exact likelihood identities and abstention."""
from itertools import combinations

import numpy as np
import pytest

from research.llm_rsi.phase3 import dialects as d, dialect_law as law


def test_projection_on_all_covers_and_likelihood():
    rng=np.random.default_rng(758)
    for b,r,m in ((3,2,3),(3,3,2),(4,2,1),(4,2,4),(4,4,2)):
        t,p=d.example(b+r+m,rng.normal(size=4),b,r,m)
        x=t.x.astype(float)
        proj=np.eye(len(x))-x@np.linalg.pinv(x)
        assert np.allclose(x.T@t.z,0) and np.isclose(t.rho,proj[p][:,p].sum())
        theta=rng.normal(size=4)
        for pick in combinations(range(len(x)),b):
            if not x[list(pick)].any(0).all():
                continue
            e=proj[:,pick].sum(1)
            assert np.isclose(e@e,t.rho)
            log_ratio=(np.square(t.z).sum()-np.square(t.z-np.outer(e,theta)).sum())/2
            assert np.isclose(log_ratio,t.summary(np.array(pick))@theta-t.rho*(theta@theta)/2)
        with pytest.raises(ValueError):
            t.summary(np.full(b,-1))


def test_no_signal_on_a_source_miss():
    e,_=law.draw(7782,d.rotation(124,5),(7,3,7))
    e.source[:]=0
    assert np.all(e.add(np.ones(5))==0) and np.all(e.vector()==0)


def test_paired_likelihood_and_worst_case_prediction():
    rng=np.random.default_rng(443)
    u=d.rotation(898,6)
    v=d.rotation(99,6)
    mat=np.zeros_like(u)
    gain=0
    for i in range(3):
        e,(p,y,_)=law.draw(i,u,(6,4,7))
        e.source=e.old.summary(p)
        c=e.new.summary(y)
        mat+=e.add(c)
        def log(t):
            return np.square(e.source+t.T@c).sum()/(2*(6/4+e.old.rho+e.new.rho))
        gain+=log(u)-log(v)
    assert np.isclose(gain,((u-v)*mat).sum())
    q=law.partial(mat)
    left,s,right=np.linalg.svd(mat)
    off=s<1e-9
    other=left[:,off]@right[off]
    pair=[q+other,q-other]
    for t in pair:
        assert np.allclose(t@t.T,np.eye(6))
        assert np.isclose((t*mat).sum(),s.sum())
    g=rng.normal(size=u.shape)@other.T@other
    err=np.mean([np.square(t-q-g).sum() for t in pair])
    assert np.isclose(err,off.sum()+np.square(g).sum())
    assert np.array_equal(law.partial(np.zeros_like(mat)), np.zeros_like(mat))
