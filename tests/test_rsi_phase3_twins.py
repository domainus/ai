from itertools import product

import numpy as np
import pytest

from research.llm_rsi.phase3 import twins as t, twins_audit as a


def test_solve_has_no_route_from_diagnostic_truth():
    j = t.law(177)
    stream = t.school("toy",j,"left",n=3)
    clean,h,rows = t.solve(t.FIXED,stream,True)
    decoy = [(z,np.full_like(y,-2)) for z,y in stream]
    other,h2,_ = t.solve(t.FIXED,decoy,True)
    assert np.array_equal(clean,other)
    assert all(np.array_equal(v.chosen,w.chosen) for v,w in zip(h,h2,strict=True))
    assert all(z<=y<=3 and 3*t.K<=s<=3*t.frame.CAP for y,z,s in rows)
    for code in ("B4","1A"*4,"A0"*4,None):
        with pytest.raises(ValueError):
            t.parse(code)


def test_reflection_equivariance_including_zero():
    j = t.law(178)
    raw = t.school("test",j,"a",n=4)
    rng = np.random.default_rng(1)
    r = np.eye(t.D)[rng.permutation(t.D)]*rng.choice([-1,1],t.D)
    rotated = [(t.Practice(z.x@r,z.field@r,z.board,z.edges),truth) for z,truth in raw]
    for rule in (t.FIXED,t.ZERO):
        b,_,rows = t.solve(rule,raw)
        c,_,alt = t.solve(rule,rotated)
        assert rows==alt and np.allclose(r.T@b@r,c,atol=1e-4)
        assert np.allclose(b,-b.T)
    assert np.allclose(a.degree(rotated),r.T@a.degree(raw)@r,atol=1e-4)


def test_cross_averages_over_a_finite_commuting_group():
    # Two planes, independent flips and both permutations are sufficient.
    j = np.kron(np.eye(2),np.array([[0.,1.],[-1.,0.]]))
    rng = np.random.default_rng(231)
    def orbit():
        x = rng.normal(size=(4,4))
        b = x-x.T
        values = []
        for s,u,v in product((-1,1),repeat=3):
            r = np.diag([u,u,v,v])
            if s>0:
                r = r[[2,3,0,1]]
            values.append(r.T@b@r)
        tau = (b*j).sum()/4
        assert np.allclose(np.mean(values,axis=0),tau*j)
        return np.stack(values),tau
    x,p = orbit()
    y,q = orbit()
    assert np.allclose((x[:,None]*y).sum((-1,-2)).mean()/4,p*q)
    assert np.allclose((x*x).sum((-1,-2)).mean()/4-p*p,((x-p*j)**2).sum()/32)
    shared = np.stack([j,-j])
    assert not shared.mean(0).any() and (shared*shared).sum()/8==1


def test_degree_signal_exhaustive_small_mask():
    # k=m=2. Force 00 and average over the other three fair links.
    x = np.array([[1.,4.],[2.,7.]])
    values = []
    for a1,b,c in product((0,1),repeat=3):
        graph = np.array([[1,a1],[b,c]])
        degree = np.stack([graph.sum(1),graph.sum(0)])
        values.append(((degree-1)*x).sum())
    assert np.mean(values)==.5*x[:,0].sum()
