import numpy as np
import pytest

pytest.importorskip("scipy")
from research.llm_rsi.phase3 import refit as f, refit_law as law, refit_data as p


def test_low_rank_edits_include_both_views_and_use_the_same_competitor():
    rng=np.random.default_rng(910)
    for r in (1,2,3):
        for d in (4,13):
            x,y=rng.normal(size=(2,2,4,r,d))
            for ridge in (1.e-3,1.):
                base=f.fit(x,y,ridge)
                inverse=np.linalg.inv(base)
                margin,refit=f.costs(x,y,inverse)
                assert np.all(margin>=refit-1.e-9)
                value=f.pair_scores(x,y,f.metric(inverse))
                for b in (0,1):
                    for j,(a,c) in enumerate(zip(*np.triu_indices(4,1))):
                        rival=y.copy()
                        rival[b,a],rival[b,c]=y[b,c],y[b,a]
                        alt=f.fit(x,rival,ridge)
                        assert np.isclose(f.matrix_score(alt)-f.matrix_score(base),refit[b,j],atol=1.e-8)
                        expected=value[b,a,a]+value[b,c,c]-value[b,a,c]-value[b,c,a]
                        assert np.isclose(expected,margin[b,j],atol=1.e-8)
                        order=np.tile(np.arange(4),(2,1))
                        pick=np.full(2,-1)
                        pick[b]=j
                        assert np.array_equal(f.swaps(order,y,pick)[1],rival)


def test_small_ridge_locks_an_arbitrary_order_below_rank_but_not_at_equality():
    rng=np.random.default_rng(1001)
    x,y=rng.normal(size=(2,3,3,2,24))
    z=f.pair_scores(x,y,f.metric(np.linalg.inv(f.fit(x,y,1.e-7))))*1.e-7
    def kernel(s,d):
        h=f.flatten(d)
        w=np.eye(h.shape[1])-np.linalg.pinv(h)@h
        return f.pair_scores(s,s,w)/4
    k=kernel(x+y,x-y)+kernel(x-y,x+y)
    np.testing.assert_allclose(z,k,atol=1.e-5)
    ii=np.arange(3)
    diag=z[:,ii,ii]
    assert np.all((diag[:,:,None]+diag[:,None,:]-2*z)[:,~np.eye(3,dtype=bool)]>0)
    s=np.array([[2.,0,1],[2.,0,-1],[0,1.,0]])/np.array([[np.sqrt(14)],[np.sqrt(14)],[np.sqrt(2)]])
    d=np.array([[-1.,2,2],[1.,2,2],[0,0,1.]])/np.array([[np.sqrt(14)],[np.sqrt(14)],[np.sqrt(2)]])
    xx,yy=((s+d)[None,:,None,:],(s-d)[None,:,None,:])
    for rows in (xx,yy):
        np.testing.assert_allclose(np.linalg.norm(rows,axis=-1),1.)
    cost,_=f.costs(xx,yy,np.linalg.inv(f.fit(xx,yy,1.e-9)))
    assert cost[0,0]==pytest.approx((4/7+1/2-4)/2)


def test_square_simplification_is_pathwise():
    rng=np.random.default_rng(506)
    for n in (4,7):
        for r in (1,2):
            l=np.exp(rng.normal(size=n))
            x,y=rng.normal(size=(2,n,n))
            u,v=x[:r],y[:r]
            def null(a):
                return np.linalg.svd(a[r:])[2][-r:].T
            q,w=null(x),null(y)
            true=np.stack([x,y*np.sqrt(l)])
            alt=true.copy()
            alt[:,:r]=true[::-1,:r]
            volume=lambda a:2*np.linalg.slogdet(a)[1].sum()
            expected=volume(alt)-volume(true)
            assert law.reduced(l,q,w,u,v)==pytest.approx(expected)
            assert law.compression(l,q)>0
            assert law.compression(np.ones(n)*.04,q)==pytest.approx(0)
            assert law.reduced(11*l,q,w,u,v)==pytest.approx(expected)
            for m in (r, n-1,n):
                def vol(a):
                    return np.linalg.slogdet(a[:,:m]@np.swapaxes(a[:,:m],-1,-2))[1].sum()
                cost=vol(alt)-vol(true)
                new=true*np.array([1,3])[:,None,None]
                change=new.copy()
                change[:,:r]=new[::-1,:r]
                assert cost==pytest.approx(vol(change)-vol(new))


def test_common_shape_expected_cost_brackets():
    rng=np.random.default_rng(570)
    for n,d,r in ((7,4,2),(6,5,3),(40,12,2)):
        draws=3000
        q=np.linalg.qr(rng.normal(size=(draws,n,d)))[0][:,:r]
        h=np.linalg.eigvalsh(q@q.swapaxes(-1,-2))
        rho=.66
        z=4*rho**2/(1-rho**2)
        values=np.log1p(z*h*(1-h)).sum(-1)
        lo,hi=law.scale_bounds(n,d,r,rho)
        assert lo<values.mean()<hi
        g=(h*(1-h)).sum(-1)
        assert abs(g.mean()-hi/z)<5*g.std()/np.sqrt(draws)
    assert law.scale_bounds(7,8,2,.9)==(0.,0.)


def test_distinct_alias_population_and_alignment():
    rng=np.random.default_rng(567)
    v=rng.normal(size=(6144,6))
    ids=np.arange(30).reshape(10,3)
    a,b=law.population(v,ids)
    for sign,ref in ((1,a),(-1,b)):
        u=np.concatenate([v[ids[:,i]]+sign*v[ids[:,j]] for i in range(3) for j in range(3) if i!=j])
        np.testing.assert_allclose(ref,u.T@u/(2*len(u)))
    for eps in (0,.04):
        x,y,book=p.sample(v,811,24,[1],eps)
        z=p.actual(book)
        assert x.shape==y.shape==(24,8,2,6)
        if not eps:
            assert (z[:,:,0]==z[:,:,1]).all()
