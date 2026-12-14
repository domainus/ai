import itertools
from math import comb

import numpy as np
import pytest
pytest.importorskip("scipy")
from research.llm_rsi.phase3 import tied_range as k, tied


def test_endpoint_and_exact_mass():
    for m in range(2,13):
        for d in range(1,m+1):
            for r in range(1,m//2+1):
                rates=list(k.patterns(m,d,r))
                assert all(g<=a+1.e-12 for _,g,a in rates)
                assert sum(np.exp(a) for _,g,a in rates)==pytest.approx(1.)
                peak,off=k.intercept(m,d,r)
                assert peak==min(d,r,m-d) and off<=1.e-12
                assert sum(i==peak for i,g,a in rates)==1
    assert k.bounds(8,8,2,.3)==(0.,0.)
    assert k.intercept(2,1,1)[1]==pytest.approx(-2*np.log(2))


def test_fixed_marks_and_log_volume():
    m,d,r=8,5,2
    frame=np.linalg.qr(np.random.default_rng(931).normal(size=(8192,m,d)))[0]
    support=list(itertools.combinations(range(m),d))
    mass=np.linalg.det(frame[:,support])**2
    for row in itertools.product((0,1),repeat=2*r):
        mask=np.array([all((j in s)==flag for j,flag in enumerate(row)) for s in support])
        u=sum(row)
        if u<1:
            assert not mask.any()
            continue
        w=mass[:,mask].sum(1)
        target=k.log_volume(m,d,u)+k.log_volume(m-u,m-d,2*r-u)
        assert abs(np.log(w).mean()-target)<.09
        assert abs(w.mean()-mask.sum()/comb(m,d))<.0035


def test_information_range():
    for m,d,r in [(8,1,2),(8,3,4),(10,8,3),(16,7,2),(160,128,2)]:
        for rho in (.5,.96):
            lo,hi=k.bounds(m,d,r,rho)
            assert 0<=lo<=hi<=1
            z,_=tied.prediction(m,d,r,rho,8192,941)
            z=z*(1-rho**2)/(2*r*d*rho**2)
            pad=5*z.std()/np.sqrt(len(z))
            assert lo-pad<=z.mean()<=hi+pad
    lo,hi=k.bounds(160,128,2,.96)
    assert .0562<lo<hi<.0570


@pytest.mark.parametrize("m,d,r,offset", [
    (6,2,3,-13/6), (6,4,3,-13/6), (10,2,4,-341/140), (10,8,4,-341/140),
])
def test_multiple_maximizing_minors(m,d,r,offset):
    # Compute the entire leading coefficient, without grouping by pattern.
    h=min(d,m-d)
    assert k.intercept(m,d,r)==pytest.approx((h,offset))
    frame=np.linalg.qr(np.random.default_rng(548).normal(size=(8192,m,d)))[0]
    sign=np.r_[np.ones(r),-np.ones(r),np.zeros(m-2*r)]
    sets=np.array(list(itertools.combinations(range(m),d)))
    for tag in (-h,h):
        winning=sets[sign[sets].sum(1)==tag]
        assert len(winning)==comb(r,h)>1
        mass=(np.linalg.det(frame[:,winning])**2).sum(1)
        assert abs(np.log(mass).mean()-offset)<.065
