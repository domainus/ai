from fractions import Fraction

import numpy as np
import pytest

from research.llm_rsi.phase3 import factor_lesson as l, factor_square as sq
from research.llm_rsi.phase3 import factor_search as s, factor_exact as x, factors as f
from research.llm_rsi.phase3 import factor_square_trial as trial


def test_bisection_chooses_signed_average_and_stays_linear():
    rng=np.random.default_rng(525)
    for m,n in [(1,1),(87,1),(1,54),(32,31),(53,78),(16,16),(25,9)]:
        for unit in [False,True]:
            if unit and m<=n:
                continue
            t=rng.integers(0,8,(2,m+1,n+1))
            t[0,:,n]=t[1,m,:]=0
            t[0,:,0]=7
            t[1,0,min(n,m):]=0
            t[1,0,0]=1
            def read(*args):
                return Fraction(int(t[args]),7)
            c=sq.find(m,n,read,unit=unit)
            i,j=c.i,c.j
            gap=sum(read(0,a,0) for a in range(m))-sum(read(1,0,b) for b in range(n))
            if unit:
                gap=m-n
            assert c.defect==read(0,i,j)+read(1,i+1,j)-read(1,i,j)-read(0,i,j+1)
            assert c.defect*m*n>=gap>0
            assert c.queries<=3*(m+n-2)+(1 if unit else m+n)


def test_perimeter_no_gap_and_guards():
    assert sq.find(2,2,lambda *_:0) is None
    with pytest.raises(ValueError):
        sq.find(2,2,lambda *_:1,unit=True)
    with pytest.raises(ValueError):
        sq.find(1,3,lambda *_:2)


def test_exact_mistake_even_with_inexact_challenger():
    seen=0
    rng=np.random.default_rng(725)
    for key in range(30):
        job=f.sample(7,1.1,[713,key])
        d=l.Decisions(job,rng.standard_normal(s.DIM))
        a=d.greedy()
        costs,words,_=x.solve(job)
        b=words[0,:costs[0]].tolist()
        if len(a)<=len(b):
            continue
        assert all(d.value(r,p)==1 for r,p in zip(l.Grid(d,a,b).prefix[0],a))
        while len(a)>len(b):
            g=l.Grid(d,a,b)
            c=g.locate()
            assert c.defect>=1
            assert sum(g.defect(i,j) for i in range(len(a)) for j in range(len(b)))==(
                len(a)-sum(g.read(1,0,j) for j in range(len(b))))
            audit=trial.Audit(d)
            i,calls=l.bisect(g,lambda r,_:audit.size(r))
            assert not audit.truth(g.prefix[0][i],a[i])
            assert calls<=(len(a)-1).bit_length()
            if len(b)>costs[0]:
                seen+=1
            b.append(next(p for p in a if p not in b))
    assert seen>0


def test_certificate_replay():
    job=f.sample(7,1.1,[713,1])
    for k in range(12):
        d=l.Decisions(job,np.random.default_rng(k).standard_normal(s.DIM))
        a=d.greedy()
        sizes,words,_=x.solve(job)
        if len(a)<=sizes[0]:
            continue
        row=trial.diagnose(l.Grid(d,a,words[0,:sizes[0]].tolist()),k)
        item=dict(zip(trial.FIELDS,row,strict=True))
        assert item["exact"] and item["challenger"]<item["greedy"]
        assert item["errors"].count("1")>=1
        assert item["reads"]<=3*(item["greedy"]+item["challenger"]-2)+1
        return
    pytest.fail("expected a strict improvement")


def test_bridge_alone_creates_a_dipole():
    # On an 8-by-8 grid cut off a two-cell strip at the entrance.
    # Keep the rest. From the lower of the two cells the bridge goes right.
    n=8
    i,j=np.indices((n+1,n+1))
    horizontal=2*(n-j)
    vertical=2*(n-i)
    horizontal[0,0]+=1
    vertical[1,1]-=1
    def defect():
        return np.diff(vertical,axis=0)[:,:n]-np.diff(horizontal,axis=1)[:n]
    assert np.count_nonzero(defect())==3
    # Also route down from cell (0,0) to (0,1) before assigning that strip.
    horizontal[0,1]+=1
    assert np.count_nonzero(defect())==1 and defect()[1,1]==1
