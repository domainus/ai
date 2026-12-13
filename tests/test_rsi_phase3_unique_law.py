from itertools import combinations

import numpy as np
import pytest

from research.llm_rsi.phase3 import unique as u, unique_law as law


def test_complete_version_cells_and_conditional_accuracy():
    n=5
    truth=np.arange(1<<10,dtype=np.uint64)
    noise=np.full(len(truth),5678,dtype=np.uint64)
    for cost in (2,6,8):
        r=u.run(n,truth,noise,cost,u.rule(B=1))
        rows,idx=np.unique(r.probes,axis=0,return_inverse=True)
        counts=np.zeros((len(rows),11),int)
        np.add.at(counts,(idx.reshape(-1),np.bitwise_count(truth)),1)
        for row,observed in zip(rows,counts):
            assert [law.versions(n,k,row) for k in range(11)]==observed.tolist()
        posterior=[]
        for row,goal,out in zip(r.probes,truth,r.answer):
            posterior.append(law.conditional(n,goal.item().bit_count(),row,out)[0])
        assert abs(sum(posterior)-r.audit(n,truth).sum())<1e-10
    with pytest.raises(ValueError):
        law.versions(n,2,[3,35])


def test_two_insert_bound_by_direct_enumeration():
    for n,k,cost in ((4,2,4),(5,5,8),(6,2,7)):
        truth=np.array([sum(1<<i for i in group)
                        for group in combinations(range(len(u.pairs(n))),k)],np.uint64)
        mat=(u.masks(n)[:,None]&truth[None,:])!=0
        def count(at):
            small=mat[:,at].sum(1)
            return (np.minimum(small,1<<(cost-2))+np.minimum(at.sum()-small,1<<(cost-2))).max()
        ceiling=law.limits(n,k,cost)
        assert max(count(v)+count(~v) for v in mat)==ceiling["second"]
        assert ceiling["second"]<=ceiling["first"]<=ceiling["bit"]
    assert law.limits(10,4,17)["second"]==129173
    assert law.limits(5,5,8)==dict(count=252,bit=252,first=252,second=240)
