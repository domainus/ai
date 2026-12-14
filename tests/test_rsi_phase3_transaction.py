from itertools import combinations, permutations, product

import numpy as np
import pytest

pytest.importorskip("scipy")
from research.llm_rsi.phase3 import transaction as tx


def test_truth_table_optimum():
    """Price every Boolean function, including XOR and equivalence."""
    rng=np.random.default_rng(912)
    for eps in (0.,.04,.29):
        for _ in range(30):
            x=rng.uniform(.01,.99,size=2)
            d=rng.normal(size=(2,4))
            ans,j,_=tx.market(x,d@d.T,eps)
            states=np.array(list(product([False,True],repeat=2)))
            law=np.where(states,x,1-x)
            p=law.prod(1)
            v=(law[:,::-1]*(2*states-1))@d
            fi=[]
            for mask in np.array(list(product([0,1],repeat=4)))[1:-1]:
                a=p@mask
                fi.append(np.linalg.norm(mask@v)**2/(a*(1-a)+tx.bit.offset(eps)))
            assert np.isclose(max(fi),ans[0,0])
            # Every randomized truth table is bounded as well.
            q=rng.uniform(size=(100,4))
            m=q@p
            assert np.max(((q@v)**2).sum(1)/(m*(1-m)+tx.bit.offset(eps)))<=max(fi)+1.e-12


def test_cliff_and_dependence():
    for eps in (0.,.0001,.04,.32):
        x=tx.threshold(eps)
        assert 2**-.5<x<=1
        for t in np.linspace(.03,.999,99):
            f=tx.information(t,eps)
            assert (2*tx.information(t*t,eps)>f)==(t>x)
    # P(00)=P(11)=.25+z, P(10)=P(01)=.25-z, at z=0.
    for eps in (0.,.04):
        assert 4/(.25+tx.bit.offset(eps))>1/(.25*.75+tx.bit.offset(eps))


def test_assignment():
    g=np.random.default_rng(24).normal(size=(5,5))
    for k in range(1,6):
        left,right=tx.assignment(g,k)
        best=max(sum(g[i,j] for i,j in zip(u,v)) for u in combinations(range(5),k)
                 for v in permutations(range(5),k))
        assert len(left)==len(set(left))==len(set(right))==k
        assert np.isclose(g[left,right].sum(),best)
    with pytest.raises(ValueError):
        tx.assignment(g,6)


@pytest.mark.parametrize("eps",[0.,.04])
def test_transaction(eps):
    rng=np.random.default_rng(1)
    n,k,b=5,7,12
    w=rng.normal(size=(k,k))/20
    data=tuple(rng.normal(size=s)/3 for s in [(b,k),(b,k),(b,n,k),(b,n,k),(b,n)])
    d=rng.normal(size=(b,n))
    grads=np.stack([tx.rule.backward(tuple(x[i:i+1] for x in data),d[i:i+1]).ravel() for i in range(b)])
    assert np.allclose(tx.gram(data,d),grads@grads.T)
    y=rng.integers(n,size=b)
    coins=rng.random((b,1))
    for mode in ("single","pairs","both"):
        q=tx.queries(data,w,eps,mode,4)
        z=q.answer(y,coins,eps)
        check=tx.train.h.task.sqlite_check
        ok=[all(not check(int(y[i]),~mask[None])[0] for i,mask in zip(rows,masks))
            for rows,masks in zip(q.rows,q.events)]
        assert np.array_equal(z,np.array(ok)^(coins[:4,0]<eps))
        obs=tx.observe(data,q,z,eps)
        val,g=tx.loss(obs,w)
        assert val>0
        v=rng.normal(size=w.shape)
        dy=(tx.loss(obs,w+1.e-6*v)[0]-tx.loss(obs,w-1.e-6*v)[0])/2.e-6
        assert dy==pytest.approx(np.sum(g*v),rel=1.e-7,abs=1.e-7)
        p=tx.train.distribution(data,w)
        fi=0.
        for ids,masks in zip(q.rows,q.events):
            x=(p[ids]*masks).sum(1)
            a=x.prod()
            grad=tx.rule.backward(tuple(x[ids] for x in data),
                                  (x[::-1,None]*p[ids])*(masks-x[:,None]))
            fi+=(grad**2).sum()/(a*(1-a)+tx.bit.offset(eps))
        assert fi==pytest.approx(q.price)
        if mode=="single":
            assert fi==pytest.approx(q.baseline)
        if mode=="both":
            assert fi>=q.baseline-1.e-10
    with pytest.raises(ValueError):
        tx.Batch(np.zeros_like(q.rows),q.events,0,0)
