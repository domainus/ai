from itertools import combinations
from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase3 import unique_split as d

u=d.u


def check(n,pool,actual,tag):
    probes,r=d.isolate(n,pool,actual,u.tape(tag,len(pool)))
    volume,depth,answer=r.T
    m=np.bitwise_count(pool)
    active=probes&((1<<n)-1)
    assert np.array_equal(active!=0,np.arange(7)<depth[:,None])
    assert np.array_equal((u.masks(n)[active]&actual[:,None])!=0,probes>>n)
    assert ((answer&actual)==answer).all() and (np.bitwise_count(answer)==1).all()
    assert ((m<=volume)&(volume<2*m)).all()
    assert (depth<=np.ceil(np.log2(volume))).all()
    assert (depth<=np.ceil(np.log2(m.astype(float)))+1).all()
    return depth


def test_every_joint_assignment_on_five_columns():
    ids=np.arange(3**10,dtype=np.uint64)
    digits=ids[:,None]//(np.uint64(3)**np.arange(10,dtype=np.uint64))%3
    bits=np.uint64(1)<<np.arange(10,dtype=np.uint64)
    pool=(digits>0)@bits
    truth=(digits==2)@bits
    mask=truth!=0
    check(5,pool[mask],truth[mask],"ternary")


def test_extra_bit_is_necessary_and_all_six_column_singletons_fit():
    # No first question can give seven or eight of the fifteen possible edges.
    assert all(max(comb(i,2),15-comb(i,2))>8 for i in range(7))
    pool=np.arange(1,2**15,dtype=np.uint64)
    v=np.uint64(1)<<np.arange(15,dtype=np.uint64)
    i,j=np.nonzero(pool[:,None]&v)
    assert check(6,pool[i],v[j],"singleton").max()==5
    _,r=d.isolate(6,np.full(15,2**15-1,np.uint64),v,np.full(15,27,np.uint64))
    assert r[:,1].max()==5


def test_large_and_invalid_focuses():
    rng=np.random.default_rng(524)
    pool=rng.integers(1,1<<55,size=3000,dtype=np.uint64)
    truth=pool&rng.integers(1,1<<55,size=3000,dtype=np.uint64)
    check(11,pool,truth,"large")
    with pytest.raises(ValueError):
        d.isolate(11,pool,np.zeros_like(pool),pool)
    with pytest.raises(ValueError):
        d.isolate(11,pool,~pool,pool)


def test_sql_outcomes_and_original_reviewer_score():
    n=6
    graph=u.tasks("test",n,4,32)
    tapes=u.tape("test",len(graph))
    for mode in d.METHODS:
        r,info=d.run(n,graph,tapes,14,mode)
        r.audit(n,graph)
        assert info["scored"]<=info["slots"] and info["splits"]<=info["bound"]
        for h,questions in zip(graph,r.probes):
            rows=questions%64
            assert np.array_equal(u.sqlite_test(n,h,rows),questions>>6)
            if mode!="exhaustive":
                continue
            # Independent set representation. Compare the actual maximum, allowing any tie.
            edges=set(combinations(range(n),2))
            all_tests=[set(combinations([i for i in range(n) if int(s)>>i&1],2)) for s in range(64)]
            known=set()
            pending=[]
            for word in questions[questions>0]:
                available=[a&edges for a in all_tests if not a&known and a&edges and not any(c<=a for c in pending)]
                def value(a):
                    if not pending:
                        return -abs(len(a)-min(7,len(edges)/2))
                    def score(c):
                        x=len(c&a)/len(c)
                        return 4*x*(1-x)-.5*len(a-c)
                    return score(min(pending,key=len))
                picked=all_tests[word%64]&edges
                assert picked in available and value(picked)==pytest.approx(max(map(value,available)))
                if word>>6:
                    pending.append(picked)
                else:
                    edges-=picked
                    pending=[c-picked for c in pending]
                for c in pending:
                    if len(c)==1:
                        known|=c
                edges-=known
                pending=list(dict.fromkeys(frozenset(c) for c in pending
                                            if not c&known and not any(z<c for z in pending)))


def test_isolator_is_not_pointwise_optimal():
    # Tree 01,12,13,04. Greedy starts with a block of three.
    pairs=u.pairs(5)
    bits=[1<<pairs.index(e) for e in [(0,1),(1,2),(1,3),(0,4)]]
    pool=np.full(4,sum(bits),np.uint64)
    _,r=d.isolate(5,pool,np.array(bits,np.uint64),np.zeros(4,np.uint64))
    assert r[:,0].tolist()==[5]*4 and r[:,1].max()==3
    # Instead first probe 0,1,4 then one of the two remaining edges.
    assert int(u.masks(5)[19])&sum(bits)==bits[0]+bits[3]
