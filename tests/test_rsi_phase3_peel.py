from itertools import combinations,product
from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase3 import peel


def brute(n,k,m,flags):
    edges=[sum(1<<j for j in js) for js in combinations(range(n),k)]
    start=sum(int(t)<<i for i,t in enumerate(flags))
    rows=[[0]*(sum(flags)+1) for _ in range(2)]
    covered=[0,0]
    unseen=[0,0]
    for reports in combinations(edges,m):
        def score(a):
            return sum(a&h==0 for h in reports)
        wrong=start
        cert=0
        for g in range(n+1):
            old=wrong
            for i in range(n):
                trial=wrong^(1<<i)
                if score(trial)!=score(wrong):
                    cert|=1<<i
                if score(trial)>score(wrong):
                    wrong=trial
            for j,condition in enumerate((g==0,wrong==old)):
                if condition:
                    rows[j][wrong.bit_count()]+=1
                    covered[j]+=cert.bit_count()
                    unseen[j]+=sum(wrong&h==0 for h in edges)-score(wrong)
            if wrong==old:
                break
    return [(tuple(v),c,u) for v,c,u in zip(rows,covered,unseen,strict=True)]


def test_exact_laws_all_orders():
    for n in range(1,5):
        for k in range(1,n+1):
            for m in range(comb(n,k)):
                for flags in product([0,1],repeat=n):
                    e=sum(flags)
                    a,b=brute(n,k,m,flags)
                    row=peel.once(n,k,m,e)
                    end=peel.terminal(n,k,m,e)
                    assert a==(row.residual,row.covered(flags),row.unseen)
                    assert b==(end.residual,end.covered,end.unseen)
                    assert row.covered(sorted(flags,reverse=True))>=a[1]
                    assert a[1]<=b[1] and a[2]<=b[2]


def test_cost_and_immediate_update():
    words=np.array([[True,True,False],[True,True,False]])
    calls=[]
    def score(x):
        calls.append(x.copy())
        return (~x[:,0]).astype(int)+(~(x[:,0]|x[:,1])).astype(int)
    out,known,y=peel.scan(words,np.array([[0,1,2],[1,0,2]]),score)
    assert np.array_equal(out,[[0,0,0],[0,1,0]])
    assert np.array_equal(known,[[1,1,0],[1,0,0]])
    assert np.array_equal(y,[2,1]) and len(calls)==4
    with pytest.raises(ValueError):
        peel.scan(words,np.zeros_like(words,int),score)


def test_order_strict_gain_with_symmetric_new_report():
    law=peel.once(3,3,0,1)
    assert law.covered([1,0,0])==0
    law=peel.once(4,3,1,1)
    assert law.covered([1,0,0,0])>law.covered([0,0,0,1])
