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


def test_numpy_scalar_width_and_overcount():
    g=peel.terminal(64,8,32,np.int64(23))
    assert .60882<g.unseen/(comb(comb(64,8),32)*(comb(64,8)-32))<.60883
    with pytest.raises(ValueError):
        peel.once(4,2,1,1).covered([1,1,0,0])


def test_backward_induction_over_all_adaptive_orders():
    from collections import defaultdict,Counter
    from math import prod

    def count(edges,bad):
        return sum(h&bad==0 for h in edges)

    def check(pool,remaining,product_prior):
        if not remaining:
            hist=Counter()
            for edges,bad,mass in pool:
                hist[bad.bit_count(),count(edges,bad)]+=mass
            return np.array([sum(hist.values()),0,0,0,0]),hist
        # First branch always uses the highest remaining error probability.
        policy=None
        for bit in remaining:
            children=defaultdict(list)
            for edges,bad,mass in pool:
                old=count(edges,bad)
                trial=count(edges,bad^bit)
                children[old,trial].append((edges,(bad^bit) if trial>old else bad,mass))
            labels=np.zeros(5,int)
            hist=Counter()
            for (old,trial),updated in children.items():
                sub,h=check(updated,[a for a in remaining if a!=bit],product_prior)
                hist+=h
                labels+=sub if old==trial else np.r_[sub[0],sub[:-1]]
            if policy is None:
                policy=labels,hist
            assert policy[1]==hist
            if product_prior:
                assert (policy[0]>=labels).all()
        return policy

    fields=[1,2,4,8]
    edges=[a+b for a,b in combinations(fields,2)]
    for product_prior in (True,False):
        worlds=defaultdict(list)
        for subset in combinations(edges,3):
            for bad in range(16):
                w=prod(p if bit&bad else 5-p for bit,p in zip(fields,[4,3,2,1],strict=True))
                if not product_prior:
                    w=(bad**2+11)%31
                worlds[count(subset,bad)].append((subset,bad,w))
        for block in worlds.values():
            check(block,fields,product_prior)
