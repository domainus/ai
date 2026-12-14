"""Small solver-free ground truths and the public continuation interface."""

from itertools import combinations

import numpy as np
import pytest

from research.llm_rsi.phase3 import factors as f, factor_exact as x, factor_fork as a, factor_search as s


def test_all_five_inputs_all_forced_choices():
    # Columns enumerate every pair subset. A column is feasible if it
    # intersects the three pairs of each requested output.
    rows=tuple(combinations(range(5),3))
    pairs=tuple(combinations(range(5),2))
    mask=np.arange(1<<len(pairs))
    cols=(mask[:,None]>>np.arange(len(pairs)))&1
    incidence=np.array([[set(pair)<=set(r) for pair in pairs] for r in rows])
    covered=cols@incidence.T>0
    cost=cols.sum(1)
    for code in range(1,1<<len(rows)):
        pick=[i for i in range(len(rows)) if code>>i&1]
        j=f.Job(5,tuple(rows[i] for i in pick))
        ok=covered[:,pick].all(1)
        p=incidence[pick].any(0).nonzero()[0]
        expected=[cost[ok].min(),*(cost[ok & (cols[:,i]==1)].min() for i in p)]
        actions=[-1,*(5*pairs[i][0]+pairs[i][1] for i in p)]
        actual,_,_=x.solve(j,actions)
        np.testing.assert_array_equal(actual,expected)


def test_last_bit_and_rejected_negative_indices():
    rows=tuple((0,1,i) for i in range(2,66))
    j=f.Job(66,rows)
    assert x.solve(j,[-1,1,65])[0].tolist()==[1,1,2]
    for picks in ([-2],[2.1],[4000000000000],[0],[[1]],[],[True]):
        with pytest.raises(ValueError):
            x.solve(j,picks)
    with pytest.raises(ValueError):
        x.solve(f.Job(67,rows+((0,1,66),)))


def test_counterfactual_regret_and_ties():
    tasks=list(a.cases(928,6))
    truth,nodes=a.exact(tasks)
    assert nodes>=len(tasks)*3
    for t,costs in zip(tasks,truth,strict=True):
        opt=int(x.solve(t.job)[0][0])
        assert opt==costs.min() and costs.max()<=opt+1
        for p,n,h in zip(t.first,costs,t.residuals,strict=True):
            assert int(n)==1+x.solve(h)[0][0]
            assert not (h.options==p).any()
        np.testing.assert_array_equal(t.values.sum(1),[(t.options==i).sum() for i in t.first])
    assert a.loss(truth,truth)["error"]==0
    answers,work=a.proposals(tasks,24*s.local("both"),3)
    assert work[1]>0 and (answers>=truth[:,None,:]).all()
    assert a.loss(np.ones((1,3))*5,np.array([[4,4,5]]))["error"]==1/3
