from itertools import product

import numpy as np
import pytest
import torch as T

from research.llm_rsi.phase3 import split_graph as s, split_judge as v, twins as t


def test_failed_polar_uses_double_only_for_failed_row(monkeypatch):
    before = T.linalg.svd
    double = []
    def fail(m):
        if m.dtype==T.float32 and (m.ndim==3 or m[0,0]==2):
            raise T.linalg.LinAlgError("one row")
        if m.dtype==T.float64:
            double.append(m[0,0].item())
        return before(m)
    monkeypatch.setattr(T.linalg,"svd",fail)
    a = T.stack([T.eye(3),2*T.eye(3),3*T.eye(3)])
    with pytest.warns(RuntimeWarning,match="polar decomposition"):
        q = s.Polar.apply(a)
    assert double==[2.]
    T.testing.assert_close(q,T.eye(3).expand_as(q))


def test_splitting_law_and_no_shared_random_links():
    shape = (s.K*s.M,)*2
    a = np.zeros(shape,dtype=np.float32)
    u = v.P
    p = t.P/u
    left = (u-t.P)/(1-t.P)
    right = (1-p)/(1-t.P)
    law = {(1,1):t.P,(0,1):0.,(1,0):0.,(0,0):0.}
    for lo,hi in ((0,left),(left,right),(right,1)):
        x,y = s.split(a,np.full(shape,(lo+hi)/2),u)
        law[x[0,-1],y[0,-1]] += (hi-lo)*(1-t.P)
    for (i,j),mass in law.items():
        assert abs(mass-(u if i else 1-u)*(p if j else 1-p))<1e-14
    row,_ = s.episode(912,t.law(911),3)
    for prob in (t.P,u,1.):
        x,y = s.split(*row[2:],prob)
        np.testing.assert_array_equal(x*y,row[2])
        for value in (x,y):
            np.testing.assert_array_equal(value,value.swapaxes(1,2))
    assert not hasattr(s.present([row],u)[0],"judge")


def test_conditional_brier_and_directional_variance():
    f = np.array([-1.,-1.,2.01])
    q = np.array([.8,.8,1.])
    assert np.isclose(f@(q.sum()-q),-.384)
    assert np.isclose(f@(np.ones(3)),.01)
    a,b = np.array([.7,.3]),np.array([.2,.8])
    f,g = np.array([.2,-.2]),np.array([-.6,.6])
    w = np.outer(f,b)+np.outer(a,g)
    pair = np.outer(a,b)
    p = .83
    value = np.zeros(3)
    for bits in product((0,1),repeat=3):
        mass = p**sum(bits)*(1-p)**(3-sum(bits))
        z = (np.array([1,*bits]).reshape(2,2)-p)/(1-p)
        trial = (w*z).sum()
        value += mass*np.array([trial,trial**2,2*(z*pair).sum()-(pair**2).sum()])
    np.testing.assert_allclose(value,[w[0,0],w[0,0]**2+p/(1-p)*(w.ravel()[1:]**2).sum(),
                                      2*pair[0,0]-(pair**2).sum()])


def test_repeated_singular_values_and_full_gradient():
    g = T.Generator().manual_seed(144)
    for a in (T.eye(4),T.diag(T.tensor([1.,2.,1.,3.]))):
        assert T.autograd.gradcheck(s.Polar.apply,(a.double().requires_grad_(),))
    row,word = s.episode(442,t.law(441),4)
    x,z,a,u = (T.from_numpy(y[None]).double() for y in row)
    lesson = s.Lesson(x,z,a,t.P)
    y = s.initial().double().requires_grad_()
    goal = T.randn((s.D,s.D),generator=g,dtype=y.dtype)
    def test(q):
        return (s.program(lesson,q)*goal).sum()
    grad, = T.autograd.grad(test(y),y)
    direction = T.randn(y.shape,generator=g,dtype=y.dtype)
    h = 1e-5
    actual = (test(y+h*direction)-test(y-h*direction))/(2*h)
    T.testing.assert_close(actual,(grad*direction).sum(),atol=2e-6,rtol=2e-6)


def test_two_ordered_scores_match_explicit_pairs():
    row,word = s.episode(453,t.law(452),3)
    inputs,judge = s.present([row],v.P)
    q = v.posterior(inputs,s.program(inputs,s.initial()),v.DEFAULT)
    p = t.P/v.P
    mat = T.from_numpy(t.law(451)[None])
    d = (inputs.field@(inputs.sources@mat)[...,None]).reshape_as(q)
    d -= d.mean(-1,keepdim=True)
    for labels in (None,T.from_numpy(word[None])):
        b = judge.reshape(1,3,s.K,s.M,s.K,s.M)
        z = (b.double()-p)/(1-p)
        if labels is not None:
            hot = T.nn.functional.one_hot(labels,s.M).double()
            z = hot[...,None,None]*hot[:,:,None,None,:,:]
        i,j = T.triu_indices(s.K,s.K,1)
        y = z.permute(0,1,2,4,3,5)[:,:,i,j]
        pair = q[:,:,i,:,None].double()*q[:,:,j,None,:].double()
        score = ((2*y*pair-pair**2).sum((-1,-2))).mean()
        T.testing.assert_close(v.quality(inputs,q,judge,labels).double(),score,atol=5e-6,rtol=5e-6)
        w = d[:,:,i,:,None]*q[:,:,j,None,:]+q[:,:,i,:,None]*d[:,:,j,None,:]
        goal = s.matrix_target(inputs,q,judge,labels)
        T.testing.assert_close((mat*goal).sum().double(),(1-p)*(w*y).sum(),
                               atol=.0003,rtol=1e-5)
