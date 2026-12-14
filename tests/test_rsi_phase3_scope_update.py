"""Small exhaustive checks for public one-bit teaching and pupil resets."""

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.special import logsumexp
from research.llm_rsi.phase3 import lesson_bit as bit, lesson_rule as rule, lesson_train as t


def test_all_splits_and_mass_bounds():
    rng=np.random.default_rng(4023)
    for n in range(2,10):
        for eps in (0.,.04,.32):
            p=rng.dirichlet(np.ones(n),size=7)
            g=rng.normal(size=(len(p),n,4))
            gram=g@g.swapaxes(1,2)
            a=bit.weighted(p,gram)
            top,direction=bit.principal(p,gram)
            low,l=bit.sharpness(p,direction,eps)
            _,cheap=bit.leading(p,a,eps,direction)
            _,full=bit.exact(p,a,eps)
            assert np.all(low*top<=cheap+1.e-10)
            assert np.all(cheap<=full+1.e-10)
            assert np.all(full<=top/(1+4*bit.offset(eps))+1.e-10)
            for i,u in enumerate(p):
                # Enumerate ordered partitions and gradients from both possible replies.
                s=np.array([list(map(int,format(x,f"0{n}b"))) for x in range(1,2**n-1)])
                prob=eps+(1-2*eps)*s
                total=0.
                for like in (prob,1-prob):
                    chance=like@u
                    diff=(like*u/chance[:,None]-u)@g[i]
                    total+=chance*(diff*diff).sum(1)
                assert full[i]==pytest.approx(total.max(),abs=1.e-10)
                _,v=bit.scalar(p[i:i+1],g[i:i+1,:,0],eps)
                z=g[i,:,0]
                assert v[0]==pytest.approx(max((s@(u*(z-z@u)))**2/
                                              ((s@u)*((1-s)@u)+bit.offset(eps))))
            order=np.take_along_axis(p,np.argsort(direction,axis=1),axis=1)
            var=(order*l*l).sum(1)
            assert np.allclose((order*l).sum(1),0.)
            assert np.all(np.diff(l,axis=1)>=-1.e-10)
            _,best=bit.exact(order,bit.weighted(order,l[:,:,None]*l[:,None,:]),eps)
            assert np.allclose(best,low*var)
    with pytest.raises(ValueError):
        bit.offset(.5)


def fixture():
    rng=np.random.default_rng(5853)
    a=rng.normal(size=(90,8))
    a/=np.linalg.norm(a,axis=1,keepdims=True)
    basis=rule.Basis(a@a.T,a)
    w=rng.normal(size=(8,8))*.18
    book=np.arange(12),np.arange(12,24)
    r=rng.integers(24,90,(10,6))
    x=rng.integers(24,90,(10,6))
    return rng,basis,book,w,x,r


def test_write_before_inference_and_gradient():
    rng,basis,book,w,x,r=fixture()
    pupil=rule.write(basis,book,w)
    empty=np.array([],int)
    for which in (x,x[:,0]):
        data=rule.design(basis,book,which,r)
        actual=rule.predict(rule.read(basis,pupil,which,r))
        assert np.allclose(actual,rule.predict(data,w))
        blank=rule.design(basis,(empty,empty),which,r)
        assert np.array_equal(rule.predict(blank,w),blank[-1])
    d=rule.gram(data)
    y,u,z,v,base=data
    vec=(np.einsum("bi,bnj->bnij",y,v)+np.einsum("bni,bj->bnij",z,u)).reshape(10,6,-1)
    assert np.allclose(vec@vec.swapaxes(1,2),d)
    obs=t.likelihood(rng.random((10,2,6))<.5,rng.random((10,2))<.5,.04)
    def loss(a):
        p=rule.predict(data,a)*t.SCALE
        return np.sum(logsumexp(p,axis=1)-logsumexp(p+obs,axis=1))
    diff=t.gradient((data,obs),w)
    for _ in range(6):
        v=rng.normal(size=w.shape)
        expected=(loss(w+v*1.e-6)-loss(w-v*1.e-6))/2.e-6
        assert (diff*v).sum()==pytest.approx(expected,abs=2.e-7)


def test_probe_binary_matches_sql_and_likelihood():
    rng=np.random.default_rng(6503)
    y=np.arange(t.N)
    c=rng.random((t.N,4))
    cases=np.concatenate([t.BINARY,rng.random((24,t.N))<.5])
    for i in range(t.N):
        assert np.array_equal(t.h.task.sqlite_check(i,cases),cases[:,i])
    probe=t.Probe(y,np.broadcast_to(t.BINARY,(t.N,4,t.N)))
    for eps in (0.,.04):
        answers=probe.read(y,c,eps)
        assert np.array_equal(answers,t.binary(y,c,eps))
        log=t.likelihood(probe.sets,answers,eps)
        assert np.array_equal(log.argmax(1),answers@(1<<np.arange(4)))
        assert np.allclose(np.exp(log).sum(1),1.)


def test_frozen_writer_and_equal_budget():
    # No large teacher or public monitor needed for this execution check.
    rng=np.random.default_rng(31415)
    v=rng.normal(size=(100,t.D)).astype(np.float32)
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    k=rule.Basis(v@v.T,v)
    def panel(b):
        return (rng.integers(100,size=(b,t.N)),rng.integers(100,size=b),
                rng.integers(t.N,size=b),rng.random((b,t.N-1)))
    rooms=[t.Room((1,g),panel(144),panel(t.ROWS)) for g in range(2)]
    records={}
    for name in ("frozen","first","full","reuse"):
        path,_,record=t.train(rooms,k,.04,name)
        assert not np.array_equal(path[-1],path[0])
        records[name]=record["log"]
        for d in record["log"]:
            assert 4*len(d["book"])+np.size(d.get("bits",[]))==576
    assert records["frozen"][0]==records["first"][0]
    assert records["frozen"][1]["sets"]!=records["first"][1]["sets"]
