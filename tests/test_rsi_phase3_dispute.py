"""Independent checks for selection, equilibrium counts and assignment budgets."""

from fractions import Fraction as Q
from itertools import permutations
from math import log, tanh, atanh

import numpy as np
import pytest
import sympy as sy

from research.llm_rsi.phase3 import dispute as d, peel
from research.llm_rsi.phase3.dispute_law import Mass


def test_exact_reentry():
    y=sy.Symbol("y")
    m=Mass(19,19,36,1)
    for k,n in ((Q(1),1),(Q(8,5),3),(Q(2),1),(Q(3),3)):
        p,q=k.numerator,k.denominator
        poly=sy.Poly(y**(p+q)-19*y**p+36*y**q-19,y)
        assert poly.count_roots(0,sy.oo)==n
        assert (m.gain(k)>0)==(n==3)
    with pytest.raises(ValueError):
        m.critical()
    assert m.trace(-2,1.6,200)[-1]>0>m.trace(-2,3,200)[-1]


def test_limits_and_intervention():
    m=Mass(3,2,3,2)
    assert m.critical()==pytest.approx(5.)
    assert m.gain(4)==0 and m.gain(6)>0
    assert m.boundary(6)==pytest.approx(0)
    for a in [Mass(9,6,8,5),Mass(6,3,5,3),Mass(11,4,8,2)]:
        beta,shift,rho=a.constants
        for k in (1,5,20,80):
            for x in (-2,-.5,0.,.3,1):
                assert a.trace(x,k,1)[0]==pytest.approx(
                    beta+2*atanh(rho*tanh((k*x-shift)/2)))
        assert a.explore(a.floor).logit(0)==pytest.approx(0)
    m=Mass(9,6,8,5)
    k=m.critical()
    assert m.gain(k-.01)<0<m.gain(k+.01)
    sep=m.boundary(32)
    assert m.trace(sep,32,1)[0]==pytest.approx(sep)
    f=m.pulse(-.4,32)
    assert 0<f<m.floor
    for sign in (-1,1):
        x=m.explore(f+sign*.001).trace(-.4,32,1)[0]
        assert sign*m.trace(x,32,30)[-1]>0
    assert sum(d.ARMS["pulse"][2])==sum(d.ARMS["split"][2])
    with pytest.raises(ValueError):
        Mass(1,2,3,1)
    with pytest.raises(ValueError):
        m.explore(1)
    with pytest.raises(ValueError):
        m.boundary(2)


def test_asymmetric_scan_by_independent_scalar_replay():
    # All portfolios on four fields, all initial error sets and pair disagreements.
    n=4
    bits=d.sql.bits(n)
    reports=(np.arange(16,dtype=np.uint64)[:,None]&bits)!=0
    panels=reports[reports.sum(1)==2]
    flags=(np.arange(64,dtype=np.uint64)[:,None]&d.sql.bits(6))!=0
    old=np.tile(reports,(len(flags),1))
    tests=(d.sql.mask(panels)*flags[:,None,:]).repeat(16,axis=1).reshape(-1,6)
    order=np.array(list(permutations(range(n))))
    perm=order[np.arange(len(old))%len(order)]
    bank=d.fit.sql.Workshop(None,tests,np.zeros(len(old),np.uint64),None)
    for mode in d.fit.MODES:
        z=np.argsort(perm,axis=1)
        scores=d.observations(bank,old,~old,z,mode).reshape(len(old),4,2)
        rows=np.arange(len(old))
        for j in range(n):
            earlier=perm[perm!=j].reshape(-1,n-1)
            schedule=np.column_stack((earlier,np.full(len(old),j)))
            for toggle in (0,1):
                start=old.copy()
                start[:,j]^=bool(toggle)
                history=[]
                def submit(word):
                    v=bank.score(word[:,None],mode,True)[:,0]*(12 if mode=="strong" else 6)
                    history.append(v)
                    return v
                peel.scan(start,schedule,submit)
                delta=np.max(history[:-1],axis=0)-history[-1]
                np.testing.assert_allclose(scores[rows,j,toggle],delta,atol=1e-12)
        truth=old.flatten()
        m=d.diagnose(scores.reshape(-1,2),truth)
        if mode=="strong":
            assert m.a==m.b and m.c==m.d
        else:
            assert m.a>m.b and m.c>m.d


def test_no_unused_scores_in_fit():
    scores=np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])
    coin=np.array([1.-1e-12,1e-12,1.-1e-12,1e-12])
    history=d.experiment([(scores,coin)])
    scores[[0,1,2,3],[1,0,1,0]]=123
    assert d.experiment([(scores,coin)])==history
    assert all(h[0]["x"]==log(1.) for h in history.values())
    with pytest.raises(ArithmeticError):
        d.diagnose(np.array([[-1,1],[1,-2]]),np.array([True,False]))
