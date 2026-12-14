"""Independent SQL, decision-tree, likelihood and student checks for the public pilot."""

from functools import lru_cache
from itertools import product

import numpy as np
import pytest

pytest.importorskip("scipy")

from research.llm_rsi.phase3 import scope_monitor as mon

h=mon.h
c=h.code
p=h.price
m=h.m


def test_release_and_sql():
    n=6
    a,b,y=h.task.roster("unit",[4],n,24)
    inv=np.argsort(h.task.storage())
    assert np.array_equal(np.take_along_axis(inv[a]//16,y,axis=1),inv[b]//16)
    assert not (a[:,:,None]==b[:,None,:]).any()
    assert len(np.unique(h.task.split()))==384
    assert len(np.unique(mon.enc.names()))==6144
    masks=np.array(list(product([False,True],repeat=n)))
    rows=np.broadcast_to(masks,y.shape+masks.shape)
    reply=h.task.insert(y,rows)
    for k in range(n):
        assert (reply[y==k]==h.task.sqlite_check(k,masks)).all()


def test_optimal_priced_certificates():
    # Arbitrary binary decisions, including abstention at any non-singleton.
    for mass in ([6,5,1],[3,1,1,1],[5,4,2,2,1],[4,4,3,2,2,1]):
        n=len(mass)
        prob=np.array(mass)/sum(mass)
        for cost in [0,1,4,6,7,9,11,17]:
            @lru_cache(None)
            def full(mask):
                total=sum(m for i,m in enumerate(mass) if mask>>i&1)
                if mask.bit_count()==1:
                    return 12*total
                return max([0]+[full(s)+full(mask^s)-total*cost for s in range(1,mask)
                                if s&mask==s])
            best=max(12*y-cost*x for x,y,_ in p.hull(prob))
            assert best*sum(mass)==pytest.approx(full(2**n-1))
        for x,y,k in p.hull(prob):
            tr=p.policy(prob,k)
            assert tr.depths()@prob==pytest.approx(x)
            assert sum(c.forecast(tr,i,0)[1]*q for i,q in enumerate(prob))==pytest.approx(y)


def test_path_likelihood_and_cost():
    q=np.array([0.,2.,1.,.5,-3.])
    tree=c.compile_tree(q)
    for i,d in enumerate(tree.depths()):
        for eps in (0.,.25):
            mean=passrate=0.
            for errors in product([False,True],repeat=len(q)-1):
                prob=eps**sum(errors)*(1-eps)**(len(errors)-sum(errors))
                trace=[]
                def ask(mask):
                    bit=(mask>>i&1)^errors[len(trace)]
                    trace.append((0,mask,bit))
                    return bit
                out=tree.query(ask,len(q))
                mean+=len(trace)*prob
                passrate+=(out==i)*prob
                book=c.Lessons(None,None,None,np.array(trace))
                _,logl=h.evidence(np.zeros((1,len(q),1)),book,eps)
                assert np.exp(logl[0,i])*(1-eps)**len(trace)==pytest.approx(
                    eps**sum(errors[:len(trace)])*(1-eps)**(len(trace)-sum(errors[:len(trace)])))
            assert (mean,passrate)==pytest.approx(c.forecast(tree,i,eps))
            assert passrate==pytest.approx((1-eps)**d)


def test_teaching_gradient_is_the_alignment_derivative():
    rng=np.random.default_rng(8)
    x=rng.normal(size=(20,7))
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    kernel=x@x.T
    refs=np.array([[0,1,2],[3,4,5]])
    new=np.array([6,7])
    pairs=np.array([[8,9],[11,14],[4,7]])
    a,b=pairs.T
    def total(pair,t):
        return m.metric(kernel,[pair],t,True)(a[:,None],b).sum()
    predicted=m.benefit(kernel,pairs,refs,new)
    for i,j in np.ndindex(refs.shape):
        example=[new[i],refs[i,j]]
        assert predicted[i,j]==pytest.approx((total(example,1.e-5)-total(example,-1.e-5))/2.e-5)
    score=m.metric(kernel,pairs,4.,True)
    square=score(refs,refs)
    assert np.max(np.abs(square))<=1+1.e-10
    assert np.allclose(square,square.swapaxes(-1,-2))
    assert np.allclose(square[:,0],score(refs,refs[:,0]))


def test_public_writers_replay_and_student():
    # Keep these tests runnable without MLX or the large embedding files.
    rng=np.random.default_rng(5)
    x=rng.normal(size=(40,10))
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    kernels=[x@x.T,x@x.T]
    t=h.public("fixture",[0],h.BUDGET)
    panel=(t[0]%40,t[1]%40,*t[2:])
    for arm in h.ARMS:
        rec=h.fit(kernels,[panel],"blind",arm)
        w=h.snapshot(rec,0)
        pairs,_,book=w.teach(kernels,panel,"blind",h.BUDGET)
        assert pairs.tolist()==rec["archive"]
        assert len(book.trace)==h.BUDGET
        assert h.summarize(t[2],book)==rec["probes"][0]
        assert h.snapshot(rec,1,0).examples==rec["archive"]
    greedy=np.array([np.eye(3)])
    test=mon.test(greedy,np.array([[0,1,2]]),np.zeros((1,16,3,3)))
    assert test["hit"]==[1,1,1] and test["gap"]==0
    assert mon.RATES[1].tolist()==[.0625,.25,1.]
