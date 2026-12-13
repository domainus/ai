"""Exhaustive small graph and adaptive counterexamples for the label-free estimator."""
from fractions import Fraction as F
from itertools import combinations,product

import numpy as np

from research.llm_rsi.phase3 import network_law as law


def tiny(bits):
    g = np.zeros((3,2,3),np.uint64)
    for i,(a,b) in enumerate(combinations(range(3),2)):
        for s,t in product(range(2),repeat=2):
            if bits>>(4*i+2*s+t)&1:
                g[a,s,b] |= np.uint64(1<<t)
                g[b,t,a] |= np.uint64(1<<s)
    return g


def test_all_graphs_weighted_with_candidate_rejection():
    p = F(2,3)
    mu,bias = law.moments(3,2,p,2)
    mass,selected,local,returns,successes,lists = [F(0)]*6
    for bits in range(1<<12):
        g = tiny(bits)
        q = p**bits.bit_count()*(1-p)**(12-bits.bit_count())
        valid = [v for v in product(range(2),repeat=3)
                 if all((int(g[i,v[i],j])>>v[j])&1 for i,j in combinations(range(3),2))]
        for v in valid:
            h = [sum(x!=y for x,y in zip(v,t)) for t in valid]
            assert law.alternatives(g,np.array(v))==tuple(h.count(j) for j in range(3))
        candidates = [v for v in reversed(valid) if v[0]!=v[1]][:2]
        returns += q*bool(candidates)
        lists += q*len(candidates)
        for truth in valid:
            joint = p**(bits.bit_count()-3)*(1-p)**(12-bits.bit_count())/8
            mass += joint
            if candidates:
                selected += joint*(truth==candidates[0])
                local += joint/sum(law.alternatives(g,np.array(candidates[0])))
                successes += joint*(truth in candidates)
    assert mass==1 and selected==returns/mu and successes==lists/mu
    assert 0<local-selected<=bias
    assert law.moments(3,2,p,3)[1]==0


def test_conditional_tree_and_redundant_check():
    # Choose another edge by the first reply, which hides a uniform fresh bit.
    weights = [F(1,5),F(1,4),F(2,5)]
    trials = {}
    for x,y,z,f,g in product(range(2),repeat=5):
        first = x^f
        error = weights[first+1]
        second = x^(y if first else z)^g
        prob = (weights[0] if f else 1-weights[0])*(error if g else 1-error)/8
        row = trials.setdefault((first,second),[F(0)]*3)
        row[0] += prob
        row[1] += prob*(not f and not g)
        row[2] += prob*(1-2*(f^g))
    for (first,_),(p,good,sign) in trials.items():
        e = weights[first+1]
        assert good==p*(1-weights[0])*(1-e)
        assert sign==p*(1-2*weights[0])*(1-2*e)
    assert F(1,5)**2/(F(1,5)**2+F(4,5)**2)==F(1,17)
    assert (F(1,2)*F(1,2))!=(F(1,2)*(0*0+1*1))


def test_numerical_bounds_and_edges():
    m,r = law.moments(12,16,law.effective(.65),2)
    assert F(12639,100)<m<F(12640,100) and 1/m<F(1,100)
    assert law.moments(12,16,law.effective(.50),0)[0]==F(1,2**18)
    assert r>1 and law.moments(12,16,law.effective(.515),2)[1]<F(2,1000)
    g = law.null(np.random.default_rng(11),30,3,64,.505)
    a = (g[...,None]>>np.arange(64,dtype=np.uint64))&1
    assert np.array_equal(a,a.transpose(0,3,4,1,2))
    assert .49<a[:,0,:,1].mean()<.52


def test_marginally_independent_mask_is_insufficient():
    joint = {}
    hit = 0
    for x,y,r,s,t,z in product(range(2),repeat=6):
        graph = iter([r,s,t])
        board = [1 if (i,j)==(x,y) else next(graph) for i,j in product(range(2),repeat=2)]
        mask = (sum(board)%2^x,z)
        key = x,y,mask
        joint[key] = joint.get(key,0)+1
        row = mask[0]^(sum(board)%2)
        guess = board[row*2:row*2+2].index(1)
        hit += (row,guess)==(x,y)
    assert len(joint)==16 and set(joint.values())=={4}
    assert F(hit,64)==F(3,4)>F(15,32)


def test_forecast_and_secondary_recount():
    from research.llm_rsi.phase3.network_check import check
    rows = check()
    assert all(a and b for _,_,_,_,a,b in rows)
    assert rows[-1][3]==(3,35) and rows[1][3]==(3697,3951)
