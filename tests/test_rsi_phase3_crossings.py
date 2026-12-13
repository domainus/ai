from math import asin, exp, pi, sqrt
from pathlib import Path
import json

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


def test_unchanged_option_cancels_noise_before_scaling():
    h = np.array([[[1.,-1.]]])
    score,changed = a.gamma_pair(h,h,h!=0,2.**-55)
    assert not changed.any() and score.item()==-1


def test_locked_public_panels():
    trial = json.loads(Path(a.__file__).with_name("crossings-8222.json").read_text())
    panels = np.array(trial["values"])
    flips = np.array(trial["changed"])
    assert panels.shape==(9,512) and flips.shape==(4,512)
    np.testing.assert_array_equal((panels>0).sum(1),[0,512,509,512,512,10,243,326,478])
    np.testing.assert_array_equal(flips.sum(1),[15,1032,16082,229327])
    assert np.all(panels[-4:][flips==0]<=0)
    assert np.all(abs(panels[:4].mean(1)-[-.8900,.0760,.0862,.3336])<=.012)
    assert np.all(abs((panels[-4:]>0).mean(1)-[.0217,.4619,.6181,.9201])<=.08)
    counts = np.array([v["count"] for v in trial["scalar"]])
    assert np.all(abs(counts/4096-[.0764,.4498,.7611,.9549])<=.035)
