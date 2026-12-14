"""Compliance checks for teaching by selection alone."""

import numpy as np
import pytest

pytest.importorskip("scipy")
from research.llm_rsi.phase3 import steer as st


@pytest.mark.parametrize("variance",[False,True])
def test_blocks_only_see_the_past(variance):
    rng = np.random.default_rng(193)
    x = rng.normal(size=(92,7))
    p = rng.uniform(size=len(x))
    v = rng.normal(size=7)
    bits = rng.integers(2,size=len(x))
    calls = []
    def ask(i):
        calls.append(i)
        return bits[i]
    i, y = st.design(x,p,v,(35,28,1),ask,variance=variance)
    assert [len(j) for j in calls]==[35,28,1]
    assert len(set(i))==64
    np.testing.assert_array_equal(y,bits[i])
    # Check the greedy rule independently by recomputing the unobserved sum.
    mu = 1./(1.+np.exp(-x@v))
    history = []
    for block in calls:
        z = -st.f.PRIOR*v+x[history].T@(bits[history]-mu[history])
        avail = np.ones(len(x),bool)
        avail[history] = False
        for h in block:
            if variance:
                hit = ((z+x*(1.-mu)[:,None])**2).sum(1)
                miss = ((z-x*mu[:,None])**2).sum(1)
                val = p*hit+(1.-p)*miss
            else:
                val = np.linalg.norm(z[None,:]+x*(p-mu)[:,None],axis=1)
            assert h == np.argmin(np.where(avail,val,np.inf))
            avail[h] = False
            z += x[h]*(p[h]-mu[h])
        history.extend(block)
    ii, _ = st.design(x,p,v,(35,28,1),lambda j:1-bits[j],variance=variance)
    np.testing.assert_array_equal(i[:35],ii[:35])
    assert (i[35:]!=ii[35:]).any()
    w = st.replace(x,i,y)
    np.testing.assert_array_equal(w,st.replace(x,i[::-1],y[::-1]))
    assert np.linalg.norm(st.residual(x[i],y,w))<1.e-6


def test_single_batch_and_exact_feedback():
    x = np.ones((128,1))
    p = np.arange(128) % 2 * .5 + .25
    v = np.zeros(1)
    blind = lambda i: np.ones(len(i))
    live = lambda i: np.zeros(len(i))
    one,_ = st.design(x,p,v,(64,),live)
    two,_ = st.design(x,p,v,(64,),blind)
    online,_ = st.design(x,p,v,(1,)*64,live)
    assert np.array_equal(one,two)
    assert p[one].sum()==32 and np.all(p[online[1:]]>.5)


def test_budget_and_answer_guards():
    x = np.ones((4,1))
    p = np.ones(4)/2
    v = np.zeros(1)
    for bad in ((0,),(),(5,), (3,2)):
        with pytest.raises(ValueError):
            st.design(x,p,v,bad,lambda _:None)
    with pytest.raises(ValueError):
        st.design(x,p,v,(1,),lambda i:np.full_like(i,2))
