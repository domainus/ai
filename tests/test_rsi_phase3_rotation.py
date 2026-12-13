from itertools import product
from math import sqrt,log

import numpy as np
import pytest

from research.llm_rsi.phase3 import rotation as r


def test_rotation_orthogonality_and_exact_frontier():
    e,h,z = np.eye(3)
    for c in (0,.15,.45,.89,1.):
        for b in (0,.4,.999,1):
            p = c*b
            if p==1:
                continue
            y = c*h+sqrt(1-c*c)*e
            x,w = r.rotate(h,z,c,p)
            assert np.allclose(np.stack([x,w])@np.stack([x,w]).T,np.eye(2))
            u = r.strength(y,x,p)
            assert np.isclose(y@x,p) and np.isclose(u@w,r.frontier(c,p))
            assert np.isclose(p*p+(1-p*p)*(u@w)**2,c*c)
    with pytest.raises(ValueError):
        r.frontier(.5,.51)
    with pytest.raises(ValueError):
        r.frontier(1,1)


def test_residual_covariance_contraction_for_arbitrary_readout():
    rng = np.random.default_rng(2)
    for _ in range(100):
        c = rng.random()
        x,w = np.linalg.qr(rng.standard_normal((8,2)))[0].T
        p,a = abs(c*x[0]),abs(c*w[0])
        assert p*p+a*a<=c*c+1e-15
        assert a/sqrt(1-p*p)<=r.frontier(c,p)+1e-12
    # Equality fails with extra observations. Combine two independently noisy scores.
    y,u,v = np.eye(3)
    h,g = .6*y+.8*u,.6*y+.8*v
    assert (h+g)@y/np.linalg.norm(h+g)>.6


def test_empirical_inverse_and_grid_contraction():
    v = np.array([.02,.8,1.,1.4,-3.,5.])
    for p,a in product((0.,.4,.92),r.TARGETS):
        c = r.cutoff(v,p,a)
        assert p<c<1
        assert r.probability(v,p,p).mean()==.5
        assert np.isclose(r.probability(v,c,p).mean(),a,atol=1e-9,rtol=0)
        assert np.all(r.probability(v,1,p)==1)
    assert 3*sqrt(log(48/.01)/(8*r.N))<.125
    # Evaluate a single conditional probability by a quadrature over the rotation noise.
    z = np.arange(-8.,8.,.0001)
    err = np.exp(-.5*z*z)
    k = r.frontier(.83,.5)
    ok = z*sqrt(1-k**2)+k*.75>0
    assert abs(err[ok].sum()/err.sum()-r.probability([.75],.83,.5)[0])<1e-4


def test_coefficients_reconstruct_unscaled_message_without_the_fields():
    t = r.t
    z,_ = t.exercise("zero",t.law(123),3)
    ev,_,_ = t.observe(z,np.zeros((t.D,t.D),np.float32))
    for code in (r.HAND,r.HOT,r.MODEL):
        d = r.message(ev.scores,z.edges,code)
        assert np.allclose(d.reshape(3,t.K,t.M).sum(-1),0,atol=1e-5)
        assert np.allclose(t.direction((d[:,None]@z.field)[:,0]),t.signal(ev,code),atol=1e-5)
    assert r.sample(np.random.default_rng(123),r.PAIRS[0],5,.7).shape==(5,2)


def test_locked_exact_means_and_recount():
    from research.llm_rsi.phase3 import rotation_trial
    means = rotation_trial.recount()
    assert means.shape==(4,4) and (means>0).all()
    with pytest.raises(ValueError):
        r.cutoff([1.,0.],.6,.8)


def test_second_teacher_can_grade_at_equal_strength():
    y,u,v = np.eye(3)
    x,h = .6*y+.8*u,.6*y+.8*v
    t = x@h
    w = (h-t*x)/sqrt(1-t*t)
    assert np.isclose(x@w,0)
    assert np.isclose(r.strength(y,x,.6)@w,(.6-.6*t)/(.8*sqrt(1-t*t)))
    assert r.strength(y,x,.6)@w>r.frontier(.6,.6)
