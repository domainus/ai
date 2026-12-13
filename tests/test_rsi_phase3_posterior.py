from fractions import Fraction as F
from functools import reduce
from itertools import combinations, permutations, product
import json
from math import exp, log, prod
from operator import xor

import numpy as np
import pytest

from research.llm_rsi.phase3 import posterior as p, relations as rel
from research.llm_rsi.phase3.domain import HERE


def test_trust_envelope_for_exact_histograms():
    # Whole path is sampled without replacement from a common, asymmetric error law.
    # The direct path is the only simple path in this graph.
    edges = np.array([[(i,i+1) for i in range(6)]])
    graph = rel.Graphs(edges,np.zeros((1,6),int),7,6)
    for errors in combinations(range(9),6):
        bag = [x%4 for x in errors]
        c = p.census(graph.kind,np.array([bag]))
        q = p.bounds(graph,np.ones_like(graph.kind,bool),c,steps=6)
        for j in range(1,7):
            sample = list(permutations(bag,j))
            count = sum(reduce(xor,row)==0 for row in sample)
            assert F(count,len(sample))<=F(int(q[0,j-1]),p.SCALE)


def test_disconnected_and_zero_cancellation():
    edges = np.array([[(0,1),(1,2),(2,3),(0,3),(3,4)]])
    graph = rel.Graphs(edges,np.array([[0,1,2,3,3]]),5,4)
    errors = np.array([[8,8,0,-1,-1]])
    q = p.bounds(graph,errors>=0,p.census(graph.kind,errors),steps=3)
    assert q[0].tolist()==[p.SCALE]*3+[0]  # extra walks can loosen zero
    q = p.bounds(graph,errors>=0,p.census(graph.kind,errors),steps=1)
    assert not q.any()


def test_log_marginal_inequality_and_tightness():
    rng = np.random.default_rng(43)
    bits = np.array(list(product(range(2),repeat=6)))
    for _ in range(100):
        score = int(rng.integers(7))
        b = rng.uniform(.01,.99)
        mass = rng.dirichlet(np.ones(64))
        p0 = mass@bits
        q = np.sort(p0)[::-1]
        f = np.log1p(b*(score-np.arange(7))/6)
        lower = p.log_lower(score,p0,b)
        assert lower<=mass@f[bits.sum(1)]+1e-12
        assert lower==pytest.approx(-np.diff(np.r_[1,q,0])@f)


def test_conditional_evidence_without_independence_of_targets():
    # Two exchangeable labs. Degree scores 0 or 6 independently and the Index
    # words are all identical inside one lab. The mean difference is zero.
    values = list(product((0,6),repeat=2))
    for a in values:
        for y in values:
            pool = np.full((2,6),sum(y)/12)
            bound = exp(p.evidence(a,pool))
            def oracle(v):
                return sum(prod(1+b*(i-j)/6 for i,j in zip(a,v)) for b in p.BETS)/len(p.BETS)
            assert bound<=(oracle(y)+oracle(y[::-1]))/2+1e-12
    assert p.evidence([6],[[0.]*6])==pytest.approx(log(1+np.mean(p.BETS)))


def test_8151_recount_and_secondary_inversion():
    record = json.loads((HERE/"posterior-8151.json").read_bytes())
    a = record["actual"]
    q = np.array(record["upper"])/record["scale"]
    assert sum(a)==26377 and q.sum()==pytest.approx(25623.5468784)
    assert record["passed"] and record["log_e"]==pytest.approx(p.evidence(a,q.tolist()))
    # Independent implementation via the telescoping masses on counts 0 through 6.
    u = np.sort(q)[:,::-1]
    masses = -np.diff(np.c_[np.ones(len(u)),u,np.zeros(len(u))],axis=1)
    delta = np.asarray(a)[:,None,None]-np.arange(7)[None,:,None]
    def mixture(m):
        f = np.log1p(np.asarray(p.BETS)*(delta-m)/(6+m))
        return log(np.exp((masses[...,None]*f).sum((0,1))).mean())
    assert mixture(0)==pytest.approx(record["log_e"])
    assert mixture(.0185)>log(100)>mixture(.0186)
