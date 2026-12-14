"""Exhaust the exchange restrictions without the matching solver."""

from itertools import product

import numpy as np

from research.llm_rsi.phase3 import factor_blame as b, factor_merge as m
from research.llm_rsi.phase3 import factors as f, factor_search as s


def subsets(a):
    return [set(x for x,use in zip(a,mask) if use) for mask in product((0,1),repeat=len(a))]


def test_every_prefix_and_every_combination_of_repairs():
    a,c = (0,1,2), (3,4,5)
    covers = subsets(a+c)
    for rows in subsets(tuple(product(a,c))):
        result = m.combine(sorted(rows),a,c)
        feasible = [u for u in covers if all(i in u or j in u for i,j in rows)]
        assert set(result.cover) in feasible
        assert len(result.cover) == len(result.matched)
        assert len(set(result.matched.values())) == len(result.matched)
        assert all((p,q) in rows for q,p in result.matched.items())
        for t in range(len(a)+1):
            opt = min(len(u) for u in feasible if set(a[:t])<=u)
            assert opt == len(a)-sum(l.index>=t for l in result.losses)
        for block in subsets(result.losses):
            u = set(a)
            for l in block:
                assert min(l.remove)==l.index
                assert set(l.rivals)<=l.add
                u = (u-l.remove)|l.add
            assert u in feasible and len(u)==len(a)-len(block)


def test_order_and_shared_pairs():
    rows = [[0,3,4],[0,2,3],[1,2,4],[1,3,5]]
    merge = m.combine(rows,[0,1,2],[4,3,2])
    assert merge.edges == {0:[4],1:[3]}
    assert not merge.losses and 2 in merge.cover
    merge = m.combine(rows,[0,1,2],[3,4,2])
    assert merge.cover == (2,3)
    assert [(l.index,l.remove,l.add) for l in merge.losses] == [(0,{0,1},{3})]


def test_active_labels_and_full_score():
    rng = np.random.default_rng(9240)
    nloss=0
    for i in range(4):
        job = f.sample(13,1.2,[9240,i])
        z = rng.standard_normal(s.DIM)*.4
        batch=s.run(job,z,16,9240,gradient=True)
        paths=[w[:k].tolist() for w,k in zip(batch.words,batch.sizes)]
        for j,a in enumerate(paths):
            merged=m.combine(job.options.tolist(),a,paths[j^1])
            assert f.verify(job,f.emit(job,merged.cover),len(job.rows)+len(merged.cover))
            nloss+=len(merged.losses)
            for how in ("avoid","random","early","late"):
                assert len(list(b.choose(job,a,merged,how,42)))==len(merged.losses)
            all_steps=[m.Exchange(k,frozenset(),frozenset(),()) for k in range(len(a))]
            events=list(b.lessons(job,a,all_steps))
            assert len(events)==batch.info[j,0]
            score=sum(b.signal(z,*event,"avoid") for event in events)
            np.testing.assert_allclose(score,batch.gradient[j],atol=1e-12)
    assert nloss>0
