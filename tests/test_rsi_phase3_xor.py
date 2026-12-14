"""Small reference problem and the public solver agree on matrix operations."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from research.llm_rsi.phase3 import xor as x, xor_law as law


def test_small_group():
    group=np.array([a for a in product(range(8),repeat=3) if law.rank(a)==3],np.uint32)
    cost,step,features=x.inspect(group,True)
    assert len(group)==168
    for r,x0 in enumerate(group):
        a=tuple(map(int,x0))
        assert cost[r]==law.cost(a)
        for (side,i,j),b in law.neighbors(a):
            k=side*6+2*i+int(j>i)
            assert step[r,k]==cost[r]-law.cost(b)
            if step[r,k]==1:
                f=features[r,k]
                assert f[26]-f[27]+f[28]-f[29]==len(law.drops(b))-len(law.drops(a))+1
    assert sum(law.chance(tuple(map(int,z)),1)>0 for z in group)==123


def test_known_witness():
    assert law.report(law.EASY)==[
        ((0,1,0),1,"0","0"),((0,2,1),3,"1","1"),
        ((1,0,1),1,"0","0"),((1,1,2),3,"1","1")]
    assert law.chance(law.TRAP,None)==0
    assert law.chance(law.TRAP,1)==Fraction(1561,6912)
    assert law.counts(law.TRAP)==(1,4,16,51,107,176,254,512,1024)
    assert law.counts(law.EASY)==(1,4,8,16,32)
    assert [law.first_escape(2**j) for j in range(8)]==[4,5,7,12,22,41,80,157]
    intervals=list(map(law.bracket,law.differences()))
    lo,hi=intervals[2]
    assert Fraction("1.20931341588")<lo<hi<Fraction("1.20931341589")
    assert all(a>hi for i,(a,b) in enumerate(intervals) if i!=2)


@pytest.mark.parametrize("n,t",[(2,2),(6,22),(9,72),(17,42),(32,64)])
def test_gate_certificate(n,t):
    a,path=x.tight(9180,n,t,40,history=True)
    assert all(x.check(row,t,x.program(n,word)) for row,word in zip(a,path))
    assert not x.check(a[0],t-1,x.program(n,path[0]))
    assert not x.check(a[0],t,[(0,n)])
    h,moves,_=x.inspect(a)
    for m in np.flatnonzero(moves[0]!=0):
        b=a.copy()
        x.step(b,np.full(len(b),m))
        assert np.array_equal(h-x.inspect(b)[0],moves[:,m])
    v=x.rule(a=5,b=-5,c=5,d=-5)
    time,paths=x.solve(a,np.arange(len(a)),v,t)
    assert all(r in (-1,t) and (r<0 or x.check(target,t,x.program(n,word)))
               for r,target,word in zip(time,a,paths))


def test_guards():
    with pytest.raises(ValueError):
        x.inspect(np.array([[1,1]]))
    with pytest.raises(ValueError):
        x.inspect(np.array([[1,4]]))
    with pytest.raises(ValueError):
        x.tight(9180,4,13,4)
    with pytest.raises(ValueError):
        x.solve(x.identity(4)[None],np.array([1]),np.zeros(31),1)
    with pytest.raises(ValueError):
        x.check(x.identity(4),1,x.program(4,[-1]))
    assert not x.check(np.array([5,2,4,8]),1,[(0,2)])
