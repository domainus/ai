from fractions import Fraction
from itertools import combinations, product
from itertools import permutations

import numpy as np
import pytest

from research.llm_rsi.phase3 import retry_credit as r, retry_grid as g, retry_cost as t
from research.llm_rsi.phase3 import xor as x, xor_credit as c


def test_every_group_and_every_valid_retry():
    for b in range(2,9):
        hit=np.array(list(product([True,False],repeat=b)))
        m=hit.sum(1)
        for k in range(1,b):
            w=r.weights(hit,k)
            assert np.allclose(w.sum(1),0)
            assert np.allclose((w*hit).sum(1),r.table(b,k)[m])
            stop=r.stops(hit,k)
            assert not w[stop<b].any()
            assert (stop>=b-k+1).all()
            for p in (0.,.03,.42,.8,1.):
                prob=p**m*(1-p)**(b-m)
                est=(w*hit).sum(1)
                var=((w*w)*(1+hit)).sum(1)
                cost,y,v=r.moment(b,k,p,1.,2.,1.)
                assert np.allclose([prob@stop,prob@est,prob@((est-y)**2+var)],[cost,y,v])
    with pytest.raises(ValueError):
        r.table(16,16)


def test_all_subsets_and_the_cross_task_correction():
    rng=np.random.default_rng(117)
    B,k=7,3
    hit=rng.random((6,B))>.45
    score=rng.normal(size=(6,B,4))
    cost,m2,u=g.moments(hit,score,k)
    for i,b in enumerate(range(k+1,B+1)):
        grads=[]
        for s in combinations(range(B),b):
            w=r.weights(hit[:,s],k)
            grads.append(np.einsum("nb,nbd->nd",w,score[:,s]))
        assert np.allclose(np.mean(grads,axis=0),u)
        assert np.allclose(np.square(grads).sum(2).mean(0),m2[i])
    triples=[cost[:,i]*(m2[:,j]-u[j]@u[l]) for i,j,l in product(range(6),repeat=3)
             if len({i,j,l})==3]
    assert np.allclose(np.mean(triples,0),g.curve(cost,m2,u))
    work=rng.integers(1,8,hit.shape)
    prices=g.moments(hit,score,k,work)[0]
    paid=[]
    length=[]
    for order in permutations(range(B),k+1):
        stop=r.stops(hit[:,order],k)
        length.append(stop)
        paid.append((work[:,order]*(np.arange(k+1)<stop[:,None])).sum(1))
    assert np.allclose(prices[0],np.mean(paid,0))
    assert np.allclose(cost[0],np.mean(length,0))


def test_horizon_frontier_against_exact_rationals():
    assert t.boundary()==pytest.approx((.513241433449,1.463715696))
    for k in (4,16,64):
        for b in (k+1,2*k,4*k):
            cost,y,v=r.moment(b,k,1/k)
            c0,z=t.hard(k,b)
            assert [cost,v+y**2]==pytest.approx([float(c0),float(z)])
    assert [t.optimum(16,Fraction(x,20))[0] for x in (4,7,10,11,14,16)]==[17,17,25,27,33,39]
    assert [t.optimum(64,Fraction(x,20))[0] for x in (4,7,10,11,14,16)]==[65,65,94,102,128,153]
    for lam in (.1,1,3,7):
        for ratio in (1.,1.5,3.):
            k=512
            b=max(k+1,int(ratio*k))
            cost,_,v=r.moment(b,k,lam/k,1,.5,.4)
            assert cost*(v+.04)/k==pytest.approx(r.limit(lam,ratio,1,.5,.04),rel=.02)
        assert r.limit(lam,1.5)<r.limit(lam,1)


def test_score_matches_independent_policy_and_central_differences():
    a,keys,h,k=c.panel(91400,6,21,12,3)
    rng=np.random.default_rng(71)
    w=rng.normal(size=x.D)
    length,path,grad=c.trace(a,keys,w,h)
    t0,p0=x.solve(a,keys,w,h)
    assert np.array_equal(t0,length) and np.array_equal(p0,path)
    current=a.copy()
    exact=np.zeros_like(grad)
    v=rng.normal(size=x.D)
    diff=np.zeros(len(a))
    for step in path.T:
        ok=np.flatnonzero(step>=0)
        if not len(ok):
            break
        _,sign,f=x.inspect(current[ok],True)
        z=f@w
        rel=np.where(sign==1,z-z[np.arange(len(ok)),step[ok],None],-np.inf)
        p=np.exp(rel)
        p/=p.sum(1,keepdims=True)
        exact[ok]+=f[np.arange(len(ok)),step[ok]]-np.einsum("bi,bid->bd",p,f)
        d=f@v
        d-=d[np.arange(len(ok)),step[ok],None]
        for eps in (-1e-5,1e-5):
            diff[ok]-=np.logaddexp.reduce(rel+eps*d,axis=1)/(2*eps)
        tmp=current[ok]
        x.step(tmp,step[ok])
        current[ok]=tmp
    assert np.allclose(exact,grad,atol=1e-12)
    assert np.allclose(grad@v,diff,atol=2e-7)
    hits,g0,_=c.estimate((a,keys,h,k),w,workers=2)
    assert np.array_equal(hits,(length==h).reshape(-1,k))
    assert np.allclose(g0,(hits-hits.mean(1,keepdims=True)).ravel()@grad/(k-1)/len(hits))


def test_asymptotic_switch_has_a_rational_bracket():
    from math import factorial

    def exp_bounds(a):
        y=sum(a**j/factorial(j) for j in range(19))
        return y,y+Fraction(3,factorial(19))

    elo,ehi=exp_bounds(Fraction(1))
    for probability,digits,sign in [
            ("0.5",700321439168,1),("0.51324143",683192787378,1),
            ("0.51324144",683192774956,-1)]:
        x=Fraction(probability)
        lo=Fraction(digits,10**12)
        hi=lo+Fraction(1,10**12)
        for a,direction in ((lo,-1),(hi,1)):
            f=a*a*(1-(1-x)*a)*(1+a)-(1-a+a*a)
            assert all(direction*(exp_a*f+x)>0 for exp_a in exp_bounds(a))
        def r(a,upper):
            return exp_bounds(a)[upper]*(1-a+a*a)
        # r is increasing. The cost factor falls.
        lower=(1/hi-1+x)*(r(lo,0)-x)-x*(2-3/ehi)*(ehi-x)
        upper=(1/lo-1+x)*(r(hi,1)-x)-x*(2-3/elo)*(elo-x)
        assert min(sign*lower,sign*upper)>0


def test_optional_pilot_hypergeometric_price_and_credit():
    # Exhaust all orders, prices depend on the outcomes and the individual attempts.
    rng=np.random.default_rng(35)
    n,B,k=5,6,2
    hit=rng.random((n,B))<.5
    hit[0]=True
    hit[1]=False
    score=rng.normal(size=(n,B,3))
    work=rng.integers(1,11,(n,B))
    for d,b in ((1,5),(2,4)):
        costs,seconds,grad=g.moments(hit,score,k,work,pilot=d)
        tasks=np.arange(n)
        result=[]
        for order in permutations(range(B)):
            y=hit[:,order]
            miss=(~y[:,:d]).any(1)
            paid=1+np.argmax(~y[:,:d],axis=1)
            paid=np.where(miss,paid,d)
            h=np.where(miss,b,k+1)
            index=paid[:,None]+np.arange(b)
            yy=y[tasks[:,None],index]
            ix=tasks[:,None]
            estimates=np.zeros_like(grad)
            for cap in (k+1,b):
                mask=h==cap
                vals=yy[mask,:cap]
                estimates[mask]=np.einsum("ib,ibd->id",r.weights(vals,k),
                        score[:,order][ix,index][mask,:cap])
                paid[mask]+=r.stops(vals,k)
            price=(work[:,order]*(np.arange(B)<paid[:,None])).sum(1)
            result.append(np.c_[price,(estimates**2).sum(1),estimates])
        assert np.allclose(np.mean(result,0),np.c_[costs[-1],seconds[-1],grad])
    x0=Fraction(1,2)
    cap,risk=t.pilot(16,x0,2)
    assert cap==32 and .801<risk/t.optimum(16,x0)[1]<.802
    assert t.adaptive(t.boundary()[0])[0]==pytest.approx(1.84440165)


def test_per_decision_scores_also_charge_each_menu_scan():
    a,keys,h,_=c.panel(91950,7,25,8,4)
    w=x.rule(a=1.,b=-1.)
    t,path,scores,stats=c.trace(a,keys,w,h,steps=True)
    _,other,total=c.trace(a,keys,w,h)
    assert np.array_equal(other,path)
    assert np.allclose(total,scores.sum(1))
    assert np.array_equal(stats[:,0,0],(x.inspect(a)[1]==1).sum(1))
    assert (stats[path<0]==0).all()
    assert ((stats[:,:,1]>0)==(path>=0)).all()
