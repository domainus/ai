import numpy as np
import pytest

from research.llm_rsi.phase3 import rule_swap as q


def test_recenter_toggles():
    rng=np.random.default_rng(42)
    m=rng.integers(-8,9,size=(16,16))
    m=np.triu(m,1)
    one=rng.integers(-8,9,size=16)
    e=q.t.Effects(one,m+m.T,None,None)
    for _ in range(8):
        a,b,c=rng.random(size=(3,16))<.5
        d,M=q.expand(e,a,b)
        def value(mask):
            x=(mask^a).astype(int)
            return x@one+x@m@x
        z=(c^b).astype(int)
        assert value(c)-value(b)==z@d+z@M@z/2


def test_budget_and_first_choice():
    rng=np.random.default_rng(814)
    mask=np.arange(50)<30
    d=rng.normal(size=50)
    m=rng.normal(size=(50,50))
    m=m+m.T
    np.fill_diagonal(m,0)
    paths=list(q.path(mask,d,m,np.zeros(50)))
    assert [int((x!=mask).sum()) for x in paths]==[2*j for j in q.MOVES]
    assert all(x.sum()==30 for x in paths)
    i,j=np.flatnonzero(paths[0]^mask)
    assert (d[i]+d[j]+m[i,j])==pytest.approx((d[:,None]+d+m)[mask[:,None]!=mask].max())


def test_equal_budget_and_offers():
    g="ab"
    bank=q.site(g,123)
    fit,exam=q.sample(g,123,0)
    repeat=([*fit[:5]],[*exam[:7]])
    first=[]
    for kind in ("current","pool","start","linear"):
        hist,logs=q.solve(g,bank,[repeat,repeat],kind)
        assert len(hist)==3
        assert all(len(bank.bank(mask))-len(bank.starter)==96 for mask in hist)
        sizes=[int(q.f.lengths(g,bank.bank(mask),exam[:7]).sum()) for mask in hist]
        for j,row in enumerate(logs):
            assert row["work"][0]==5
            assert 0<=row["delta"]==(sizes[j]-sizes[j+1])*(j+1)
        if kind!="linear":
            first.append(hist[1])
    assert np.all(first==first[0])
