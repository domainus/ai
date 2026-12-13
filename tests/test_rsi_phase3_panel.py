from fractions import Fraction as F
from itertools import combinations

import numpy as np

from research.llm_rsi.phase3 import panel_certificate as c, panel_design as p, panel_noise as law
from research.llm_rsi.phase3 import panel_trial as trial


def test_exact_panel_predictions():
    assert c.exhaustive()==16384
    assert [c.variance(8,28,r) for r in range(1,4)]==[0,F(1,144),F(55,7488)]
    assert c.ranks()=={0:[47,6],1:[41,0],2:[47,2],6:[47,4]}
    assert not c.positive(np.ones((2,2),int))


def test_tradeoff_equality_and_obstruction():
    # q=2, n=6, u=3. Every trial gives the same optimum separately.
    x=np.zeros((20,6),int)
    for i,cols in enumerate(combinations(range(6),3)):
        x[i,list(cols)]=1
    v=1-2*p.signs(np.arange(6)%3+1).astype(int)[:4]
    a,b=np.triu_indices(6,1)
    r=(v.T@v)[a,b]**2
    observed=F(int((x[:,a]*x[:,b]*r).sum()),20*3*16*16)
    gram=x.T@x
    assert np.array_equal(gram,6*np.eye(6)+4)
    assert observed-c.variance(4,3,2)==F(6*6*2,16*3*3*2*20)>0


def test_noise_from_subsets():
    # Sum every pair of error rows directly on the 28-column panel.
    w=p.signs(np.arange(28)%7+1)
    for k in range(5):
        i,j=np.triu_indices(8,1)
        hits=sum((w[i][:,a]==w[j][:,a]).all(1).sum().item() for a in combinations(range(28),k))
        assert F(hits,28*c.comb(28,k))==law.agreement("fresh",k)
    assert law.covariance("fresh",1,1)==0
    assert law.covariance("raw",1,1)==F(28,48*32)
    for m in ("balanced","shared","fresh"):
        assert law.covariance(m,7,1)==0


def test_packed_matches_direct():
    s,h,d=trial.sample(371,5,1)
    for count,method in trial.ARMS.values():
        x,g=p.design(66,16,48,20,69,count,9040)
        e=None if method=="exact" else p.guesses(73,method,s,x,g)
        got=p.reward(x,s.practice,e)
        if e is not None:
            v=e[0,-1,:,None]&s.practice[0]
            assert got[0,-1]==((v&~p.sql.mask(x[0,-1]))==0).mean()
        r=trial.run(s,h,d,5,51,count,method)
        assert 0<=r["forecast"]<=1 and len(r["hits"])==32


def test_exchange_reduces_integer_cost():
    rng=np.random.default_rng(46)
    for n,b in [(12,2),(23,16),(48,20)]:
        x=p.fx.top(rng.random((20,n)),b).astype(int)
        g=x.T@x
        y=p.exchange(x.copy(),None)
        assert ((y.T@y)**2).sum()<(g**2).sum()
        assert (y.sum(1)==b).all()


def test_pair_lower_bound_can_be_unattainable():
    assert c.variance(6,5,2)==0
    v=np.array([[j in b for j in range(6)] for b in list(combinations(range(6),3))[:5]],int)
    for a,b in combinations(v,2):
        assert sorted(np.bincount(a+2*b,minlength=4))==[1,1,2,2]
    assert sum((F(t,6)-F(1,4))**2 for t in (1,1,2,2))/4==F(1,144)
