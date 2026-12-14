from fractions import Fraction as Q
from itertools import product

import pytest

from research.llm_rsi.phase3 import unique_capacity as c, unique_budget as b


def test_retry_tangents_bound_the_small_randomized_tree_polytope():
    for costs in ((1,1),(2,3),(2,2,1)):
        for cap in (1,2,4,8):
            for weights in ((1,0,0),(0,1,0),(0,0,1),(1,1,1),(0,1,8)):
                p,l,h=c.region(costs,cap,weights)
                assert 0<=l<=h and h-l<Q(1,10**6)
                for points in product(range(9),repeat=len(costs)):
                    if sum(n*x for x,n in zip(points,costs))>cap*8:
                        continue
                    x=sum(w*(1-(1-Q(a,8))**r) for a in points for r,w in zip(c.R,weights))
                    assert x<=h*len(costs)*sum(weights)
                lift=[v for v,n in zip(p,costs) for _ in range(n)]
                intervals=[Q(0)]
                for a in lift:
                    intervals.append(intervals[-1]+a)
                breaks=sorted({(-x)%1 for x in intervals}|{Q(1)})
                prob=[Q(0)]*len(lift)
                for a,z in zip(breaks,breaks[1:]):
                    u=(a+z)/2
                    used=[int(y+u)-int(x+u) for x,y in zip(intervals,intervals[1:])]
                    assert set(used)<={0,1} and sum(used)<=cap
                    prob=[q+(z-a)*v for q,v in zip(prob,used)]
                assert prob==lift


def test_locked_prices():
    assert [a["ceil"] for a in c.certificate()]==[75300326,80110227,95892132,79018998]
    assert b.crossing(b.forecast(),[a["ceil"]/1e8 for a in c.certificate()])==[24,23,24,23]
    for args in (((1,0),1,(1,0,0)),((1,),0,(1,0,0)),((1,),1,(0,0,0))):
        with pytest.raises(ValueError):
            c.region(*args)
