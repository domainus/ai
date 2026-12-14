import numpy as np
import pytest

from research.llm_rsi.phase3 import factors as f, factor_bp as bp, factor_exact as exact
from research.llm_rsi.phase3 import factor_intervene as u, factor_repair as r
from research.llm_rsi.phase3 import factor_repair_trial as tr


def test_suffixes_respect_ban_and_prefix_even_through_peeling():
    count=0
    for k in range(12):
        j=f.sample(9,1.5,k)
        t=r.Trace(j,k)
        b=bp.run(j,bp.Policy(),1,k)
        assert np.array_equal(t.word,b.words[0,:b.sizes[0]])
        assert np.array_equal(t.base.work[:3],b.info[0])
        assert t.check(t.word)
        assert np.isfinite(u.signals(t)).all()
        assert (tr.pm.encode(t.features())>=0).all()
        for pos in range(len(t.word)):
            a=t.revise(pos,k)
            assert t.word[pos] not in a.word
            assert np.array_equal(a.word[:pos],t.word[:pos])
            assert t.check(a.word)
            count+=1
    assert count>100


def test_a_strict_mistake_has_an_optimal_veto_witness():
    seen=0
    for k in range(24):
        j=f.sample(9,1.6,k)
        t=r.Trace(j,k,bp.Policy(gain=.1))
        if not len(t.free):
            continue
        p=t.word[t.free[0]]
        costs,words,_=exact.solve(j,[-1,p])
        # The query is at a free step. Keep all earlier forced pairs.
        rows=tuple(row for row,z in zip(j.rows,t.covered,strict=True) if z>=t.free[0])
        sub=f.Job(j.n,rows)
        sizes,paths,_=exact.solve(sub,[-1,p])
        assert sizes[1]-sizes[0] in (0,1)
        if sizes[1]>sizes[0]:
            seen+=1
            assert p not in paths[0,:sizes[0]]
            repair=np.r_[t.word[:t.free[0]],paths[0,:sizes[0]]]
            assert len(repair)<len(t.word) and t.check(repair)
        assert costs[0]==t.free[0]+sizes[0]
    assert seen


def test_budget_stops_without_skipping_or_reading_overflow():
    c=np.array([4,8,1])
    order=np.arange(3)
    for val in range(10):
        rows=np.array([9,val,1])
        assert tr.prefix(rows,c,order,10,4)==(9,1,4)
        assert tr.prefix(rows,c,order,10,7)==(9,1,7)
        assert tr.prefix(rows,c,order,10,12)==(val,2,12)
    assert tr.prefix(rows,c,order,10,21)==(1,3,13)


def test_raw_indices_and_settings():
    for row in ([0,1,2**32+2],[0,1,1],[0,1,2.3],[0,2,1]):
        with pytest.raises(ValueError):
            r.solve(3,[row],3)
    with pytest.raises(ValueError):
        r.solve(3,[[0,1,2]],3,bp.Policy(alpha=0))
    x=r.Trace(f.Job(3,((0,1,2),)),0)
    assert x.check(x.revise(0,0).word)
    assert not len(x.free)
    assert u.locate(x,x.word,0)[0]==-1
