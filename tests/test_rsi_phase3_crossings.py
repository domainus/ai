from math import asin, exp, pi, sqrt

import numpy as np
import pytest

from research.llm_rsi.phase3 import crossings as a


def test_scalar_quadrature_and_singular_constant():
    nodes,w = np.polynomial.legendre.leggauss(20)
    for g in (1e-6,.01,.5,.8,.999):
        end = pi/2-asin(g)
        second = 0.
        for lo,hi in ((0,end),(end,pi/2)):
            t = lo+(nodes+1)*(hi-lo)/2
            second += 2/pi*(hi-lo)*(w@a.copying(np.cos(t),np.sin(t),g)**2)
        assert second==pytest.approx(a.copy_variance(g),rel=2e-9)
    assert a.copy_variance(1e-9)*1e-9==pytest.approx(4/pi)


def test_grid_and_gaussian_maximum():
    assert a.maximum(2)==pytest.approx(1/sqrt(pi))
    assert a.maximum(3)==pytest.approx(1.5/sqrt(pi))
    for lam in a.DELTA:
        lo,hi = a.poisson(a.RHO,lam,256)
        x,y = a.poisson(a.RHO,lam,1024)
        assert 0<lo<=x+1e-13 and x<=y<=hi+1e-13
        assert hi<1-exp(-2*lam/pi)
    assert 0<a.low_rate(True)<a.low_rate(False)<1


def test_rank_jump_grade_direct_comparison():
    rng = np.random.default_rng(735)
    h,z = rng.standard_normal((2,21,4,6))
    mask = rng.random(h.shape)<.51
    for g in (2.**-16,.2,.95):
        value,changed = a.gamma_pair(h,z,mask,g)
        ref = 0.
        for sign in (1,-1):
            scale = sqrt(1-g*g)
            x = scale*h+sign*g*z
            y = g*h-sign*scale*z
            i = x.argmax(-1)
            v = np.eye(h.shape[-1])[i]-1/h.shape[-1]
            drop = np.take_along_axis(mask,i[...,None],-1)
            ref -= (drop*v*y).sum(-1)/(2*g)
        np.testing.assert_allclose(value,ref,atol=5e-11)
        assert (value[~changed]<=0).all()


def test_tied_maxima_and_integrated_margin():
    rng = np.random.default_rng(702)
    a0,cost = a.interventions(rng,64)
    assert cost>=64*a.t.K
    assert (a0[...,0]==a0[...,1]).all() and (a0[...,0]>a0[...,2:].max(-1)).all()
    h = rng.standard_normal((8,a.t.K,a.t.M))
    mask,e,y = a.boards(rng,h)
    smooth,direct,passive,phi = a.other(h,mask,e,y)
    assert smooth.shape==direct.shape==passive.shape==phi.shape==(8,a.t.K)
    for idx in np.ndindex(phi.shape):
        i = h[idx].argmax()
        threshold = (np.delete(y[idx],i).max()-a.C*h[idx][i])/sqrt(1-a.C**2)
        assert phi[idx]==pytest.approx(exp(-threshold**2/2)/sqrt(2*pi))
