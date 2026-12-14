from itertools import product

import numpy as np
import pytest

from research.llm_rsi.phase3 import factor_credit as c, factor_fit as ft
from research.llm_rsi.phase3 import factor_search as s, factors as f
from research.llm_rsi.phase3.factor_risk import Panel, moments, unit


def test_native_details_preserve_proposals_and_full_cost_gradient():
    for n in (7, 12):
        job = f.sample(n,1.2,[5,n])
        for peel in (False,True):
            t = 8*s.local("average")
            batch = s.run(job,t,8,8,peel=peel,gradient=True,detail=True)
            plain = s.run(job,t,8,8,peel=peel,gradient=True)
            batch.replay(job)
            for name in ("words","sizes","info"):
                np.testing.assert_array_equal(getattr(batch,name),getattr(plain,name))
            np.testing.assert_allclose(batch.gradient,plain.gradient,atol=1e-12)
            np.testing.assert_allclose(c.recipes(batch)[0],ft.contrast(plain.sizes,plain.gradient),
                                       atol=1e-12)
            p = batch.steps[:,:,-1]
            np.testing.assert_array_equal((p>0).sum(1),batch.info[:,0])
            np.testing.assert_allclose(np.log(np.where(p>0,p,1)).sum(1),batch.info[:,2])
            assert (batch.steps[p==0]==0).all()
            # Null uses no winner comparison, even when the nominated attempt loses.
            tag = []
            for w,l,g in zip(batch.words,batch.sizes,batch.steps,strict=True):
                for v,x in zip(w[:l],g[:l],strict=True):
                    if v not in batch.words[0]:
                        tag.append(x[:-1])
            np.testing.assert_allclose(c.recipes(batch,"null")[0],
                                       np.sum(tag,axis=0)/len(batch.words),atol=1e-12)


def test_two_sample_grams_and_minibatch_size():
    x = np.random.default_rng(46).normal(size=(3,4,2))
    mu = x.mean(0)
    signal = mu@mu.T
    cov = (x-mu).transpose(1,0,2).reshape(4,-1)
    for m in (1,2,3,4):
        a,fhat = np.mean([moments(x[list(ids)],m)
                         for ids in product(range(3),repeat=4)],axis=0)
        np.testing.assert_allclose(fhat,signal,atol=1e-13)
        np.testing.assert_allclose(a,signal+cov@cov.T/(3*m),atol=1e-13)
    with pytest.raises(ValueError):
        moments(x,4)


def test_signal_clamp_and_matrix_orientation():
    rng = np.random.default_rng(13)
    a = rng.normal(size=(6,6))
    a = np.eye(6)+a@a.T
    b = rng.normal(size=(6,4))
    f = b@b.T
    op,_ = Panel(a+f,f).operator()
    expected = np.linalg.solve(a+f+.01*np.eye(6)*np.trace(a+f)/6,f)
    np.testing.assert_allclose(op,expected,atol=1e-13)
    x = np.array([[[1.],[1.]],[[1.],[-1.]]])
    noisy = Panel(*moments(x))
    op,eig = noisy.operator()
    assert eig[0]<0
    np.testing.assert_allclose(op,np.diag([1/1.005,0]),atol=1e-12)


def test_signal_grows_while_fidelity_falls_and_sharp_edge():
    # A=I in the unregularized model. At generation six choose equal
    # endpoint products to attain the extremal loss relative to one.
    lo,hi = .25,.8
    a = np.eye(2)
    f = np.diag([lo,hi])
    w0 = unit(np.array([1.,(lo/hi)**3.5]))
    path = [unit(np.linalg.matrix_power(f,j)@w0) for j in range(7)]
    s2 = [w@f@w for w in path]
    e2 = [(w@f@w0)**2/(w@a@w) for w in path]
    assert min(np.diff(s2))>0
    assert e2[1]>e2[0] and max(np.diff(e2[1:]))<0
    r = (hi/lo)**5
    assert e2[-1]/e2[1]==pytest.approx(4*r/(1+r)**2)
