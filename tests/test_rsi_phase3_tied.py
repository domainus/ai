import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.special import softmax

from research.llm_rsi.phase3 import refit as f, tied as t, tied_mean as law, tied_menu as menu


def test_menu_is_the_same_as_every_full_repaired_likelihood():
    rng=np.random.default_rng(512)
    for b,n,r,d in [(2,3,1,4),(3,4,2,21),(2,8,2,27)]:
        count=1+n*(n-1)//2
        rho=.53
        m=2*b*n*r
        for h in range(count):
            w,u=rng.normal(size=(2,b,n,r,d))
            y=rho*w+np.sqrt(1-rho**2)*u
            z=np.concatenate([f.flatten(w),f.flatten(u)])
            l=np.r_[np.arange(n*r),b*n*r+np.arange(n*r)]
            q=np.linalg.qr(z)[0][l]
            projection=q@q.T
            loc=np.tile(np.arange(n),(b,1))
            flags=np.full(b,-1)
            flags[0]=h-1
            center=f.swaps(loc,y,flags)[1]
            cost=[]
            for k in range(count):
                flags[0]=k-1
                order=f.swaps(loc,center,flags)[1]
                x,v=f.flatten(w),f.flatten(order)
                gram=x.T@x+v.T@v-rho*(x.T@v+v.T@x)
                cost.append(np.linalg.slogdet(gram)[1])
            truth=softmax(-m/2*np.array(cost))
            got=menu.posterior(projection[None],np.array([h]),m,rho,n,r)[0]
            np.testing.assert_allclose(got,truth,atol=1.e-11)
            reduced=t.evaluate(w,center,f.fit(w,center,1.e-13),rho)[0][0]
            np.testing.assert_allclose(reduced,np.subtract(cost[1:],cost[0]),atol=1.e-11)


def test_profile_score_equivariant_and_correlation_fit_minimizes_objective():
    rng=np.random.default_rng(31)
    x=rng.normal(size=(3,8,2,17))
    y=.75*x+.6*rng.normal(size=x.shape)
    order=np.tile(np.arange(8),(3,1))
    for rho in (.8,None):
        chosen,prob,c,_=t.classify(x,y,order,1.e-10,rho)
        g=rng.normal(size=(17,17))+6*np.eye(17)
        cand,p,k,_=t.classify(x@g,y@g,order,1.e-10,rho)
        np.testing.assert_array_equal(cand,chosen)
        np.testing.assert_allclose(p,prob)
        assert c==pytest.approx(k)
    scat=f.fit(x,y,.15)
    def score(a):
        return np.linalg.slogdet(t.pool(scat,a))[1]-len(g)/2*np.log1p(-a*a)
    best=t.estimate(scat)
    assert 0.<best<.99
    assert score(best)<=min(score(j) for j in np.linspace(0,.99,401))
    assert t.estimate(scat[::-1])<1.e-9


def test_mean_compression_both_sides_of_square_and_centering():
    rng=np.random.default_rng(4)
    v=rng.normal(size=(80,8))
    ids=np.arange(80).reshape(20,4)
    a,b=law.centered(v,ids)
    for real,target in zip(law.centered(v+np.arange(8),ids),(a,b)):
        np.testing.assert_allclose(real,target,atol=1.e-11)
    b=np.diag(np.geomspace(.03,2.,8))
    for n in (5,8,13):
        x,dx=law.projected(a,b,n,2,1500,55)
        y,dy=law.direct(a,b,n,2,5000,56)
        assert x>0 and abs(y-x)<4*np.hypot(dx,dy)
        common=law.projected(a,2*a,n,2,80,57)[0]
        assert (abs(common)<1.e-10 if n<=8 else common>0)


def test_information_fraction_and_binary_risk():
    for m,d,r in [(12,12,1),(14,7,2),(60,21,3)]:
        g,var=t.prediction(m,d,r,.23,10000,11+m)
        if d>=m:
            assert (g==0).all() and t.information(m,d,r)==0.
            continue
        factor=m/(2*r*d)
        assert factor*var.mean()==pytest.approx(t.information(m,d,r),abs=.006)
        win=np.where(g>0,1.,0.)
        slope=1-.5*np.exp(-np.maximum(g,0))
        assert abs(win.mean()-slope.mean())<.02
        assert .5<win.mean()<=1.


def test_twenty_nine_posterior_calibration():
    assert menu.simulate(4,128,.3,100,541)==(1/29,1/29,0.)
    q,p,e=menu.simulate(5,128,.2,1024,617)
    assert .4<p<.95 and abs(p-q)<4*e
