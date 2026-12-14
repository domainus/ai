"""Compare the binary support rule with literal deletion and a transitive witness."""

from fractions import Fraction
from itertools import combinations, product

import numpy as np
import pytest

from research.llm_rsi.phase3 import circuit as c


def span(rows):
    seen = {0}
    for row in rows:
        seen |= {j^row for j in seen}
    return seen


def test_exact_deletion_and_every_one_step_gain():
    for rows in product(range(8),repeat=3):
        s = c.Space(rows)
        covers = [span(rows[:i]+rows[i+1:]) for i in range(3)]
        safe = set.intersection(*covers)
        assert len(safe)==2**s.safe_rank and len(span(rows))==2**len(s)
        assert s.backed().tolist()==[row in safe for row in rows]
        labels,m = s.signatures(range(8))
        for a,b in product(range(8),repeat=2):
            assert (labels[a]==labels[b])==((a^b) in span(rows))
            assert (labels[a]==labels[b] and m[a]==m[b])==((a^b) in safe)
            if labels[a]==labels[b]:
                expanded = c.Space((*rows,a^b))
                assert expanded.safe_rank-s.safe_rank==(m[a]^m[b]).bit_count()


def test_joint_test_and_false_confirmation():
    rows = [1,2,4,8,16,32,1,64]
    proposed = [7,13,18,13,80]
    before = c.Space(rows)
    _,m = before.signatures(proposed)
    for hits in product([False,True],repeat=len(m)):
        after = c.Space(rows+[p for p,y in zip(proposed,hits) if y])
        assert after.safe_rank-before.safe_rank==c.increments(m,hits)
    # Declare span{1} true. Either off-target equation is harmless alone.
    assert c.Space([1,1,2]).safe_rank==c.Space([1,1,3]).safe_rank==1
    assert c.Space([1,1,2,3]).safe_rank==2


def test_coverage_and_greedy_bound():
    masks = [1,3,2,6,8,12,7]
    p = [Fraction(k,8) for k in (2,5,1,8,0,6,4)]
    def expected(js):
        total = 0
        for hit in product((False,True),repeat=len(js)):
            prob = Fraction(1)
            for i,ok in zip(js,hit):
                prob *= p[i] if ok else 1-p[i]
            total += prob*c.increments([masks[i] for i in js],hit)
        return total
    for k in (1,2,3,4):
        js,value = c.choose(masks,p,k)
        assert float(expected(js))==value
        best = max(map(expected,combinations(range(len(p)),k)))
        assert expected(js) >= (1-Fraction(k-1,k)**k)*best
    assert c.choose([],[],0)==([],0.)
    with pytest.raises(ValueError):
        c.choose([2],[np.nan],1)
    with pytest.raises(ValueError):
        c.choose([-1],[1.],1)


def test_packed_words_over_multiple_limbs():
    a = np.zeros((4,322))
    a[:,[1,64,300,321]] = np.eye(4)
    assert c.encode(a)==[2,1<<64,1<<300,1<<321]
    with pytest.raises(ValueError):
        c.encode(a+.1)
    with pytest.raises(ValueError):
        c.Space([-1])


def test_independent_quotient_formula():
    pytest.importorskip("scipy")
    from research.llm_rsi.phase3.circuit_stats import dependence
    for d in (1,2,3):
        for k in range(d+2):
            loss = sum(len(span(j))<2**k for j in product(range(1,2**d),repeat=k))
            assert dependence(k,d)==Fraction(loss,(2**d-1)**k)


def test_transplant_and_no_reused_pairs():
    pytest.importorskip("scipy")
    from research.llm_rsi.phase3 import circuit_trial as u
    rng = np.random.default_rng(58)
    x = rng.normal(size=(108,8))
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    z = rng.integers(0,2,(108,30)).astype(float)
    room = u.gloss.Panel(x,z,x@x.T,z@z.T/15)
    prior = u.gloss.Rule(np.eye(z.shape[1]),np.eye(x.shape[1]))
    y = rng.integers(0,3,len(z))
    h,p,b,k = u.t.study(room,y,prior,"live",0.,85,16)
    assert len(h)==7 and len(p)==96 and sum(k)<=16
    assert np.array_equal(b,y[p[:,0]]==y[p[:,1]])
    assert len({tuple(sorted(v)) for v in p})==len(p)
    a,p,b,k = u.relay.send(room,y,prior,h[-1],0.,86,count=24)
    assert len(p)==56 and len({tuple(sorted(v)) for v in p})==56
    assert np.array_equal(b,y[p[:,0]]==y[p[:,1]])
    tags = c.encode(z)
    assert len(c.Space(tags[i]^tags[j] for i,j in p[:24]))==24
    fresh = u.t.train(room,prior,tags,p,b)
    np.testing.assert_array_equal(fresh.fit.terms,a.fit.terms)
    np.testing.assert_array_equal(fresh.fit.context,a.fit.context)
