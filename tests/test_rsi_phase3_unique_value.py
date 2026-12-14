from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase3 import unique_value as v

u=v.u


def test_arbitrary_sets():
    """Optimize over actual subsets on six possible keys, including multiple positives."""
    w=(0,1,6,9,3,1,4)
    @lru_cache(None)
    def tree(opened,focus,j,t):
        if not t or not opened:
            return w[j+bool(focus)]
        if focus and len(focus)==1:
            return tree(opened-focus,frozenset(),j+1,t)
        best=0
        for m in range(1,len(focus) if focus else len(opened)+1):
            for group in combinations(focus or opened,m):
                q=frozenset(group)
                a=tree(opened-q,focus-q,j,t-1)
                b=tree(opened,q,j,t-1)
                best=max(best,a+b)
        return best
    p=v.solve(4,6,w)
    for t in range(7):
        for j in range(7):
            for a in range(7-j):
                for m in [0,*range(2,a+1)]:
                    assert p.value[t,j,a,m]==tree(frozenset(range(a)),frozenset(range(m)),j,t)


def test_simultaneous_improvement():
    for size,t in ((5,11),(6,13)):
        opt=v.solve(size,t)
        group=v.solve(size,t,policy="start")
        for step in range(1,t+1):
            group=v.solve(size,t,policy=group)
            assert np.array_equal(group.value[:step+1],opt.value[:step+1])
            assert group.root<=opt.root
        assert group.root==opt.root


def test_nested_census():
    n,t=6,12
    p=v.solve(n,t)
    order=np.arange(1<<comb(n,2),dtype=np.uint64)
    bits=np.bitwise_count(order)
    tab=v.o.orbits(n)
    graph=order[np.argsort(bits,kind="stable")][:len(tab.labels)]
    tape=np.full(len(graph),707,dtype=np.uint64)
    for width,tie in [(0,0),(16,0),(0,1),(0,2)]:
        tr=p.run(graph,tape,width,tie)
        wins=tr.audit(n,graph)
        actual=np.bincount(tab.labels[wins],minlength=len(tab.size)+1)[1:]
        x,_=p.count(707,width,tie)
        assert np.array_equal(x,actual)
        assert np.array(p.weights)[tab.rungs()]@actual<=p.root


def test_price_and_bounds():
    assert v.pay(11)==(0,0,0,3315,255,25,3)
    assert v.solve(11,22).root==250950725
    with pytest.raises(ValueError):
        v.solve(8,25)
    with pytest.raises(ValueError):
        v.solve(5,8,(0,1))
    with pytest.raises(ValueError):
        v.solve(5,8,policy=v.solve(6,8))
    with pytest.raises(ValueError):
        v.solve(5,8).count(0,17)
