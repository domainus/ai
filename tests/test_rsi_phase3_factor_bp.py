"""Independently sum all feasible covers on small incidence trees."""

import numpy as np
import pytest

from research.llm_rsi.phase3 import factor_bp as bp, factor_search as s, factors as f


def enumerate_cover(job,beta):
    pairs,inverse=np.unique(job.options,return_inverse=True)
    keep=(np.arange(1<<len(pairs))[:,None]>>np.arange(len(pairs)))&1
    valid=keep[keep[:,inverse.reshape(-1,3)].any(2).all(1)]
    w=np.exp(-beta*valid.sum(1))
    prob=w@valid/w.sum()
    return pairs,np.log(prob/(1-prob))


def test_tree_log_odds():
    for rows in [((0,1,2),),((0,1,2),(0,1,3),(0,1,4),(1,4,5)),
                 ((0,1,2),(1,2,3),(2,3,4),(3,4,5))]:
        j=f.Job(6,rows)
        for beta in (0.,.35,5.):
            pairs,cost=enumerate_cover(j,beta)
            for init in (0.,2.):
                z=bp.beliefs(j,bp.Policy(first=len(rows),beta=beta,init=init,alpha=1.))
                np.testing.assert_allclose(z[pairs],cost,atol=1e-11)


def test_no_messages_matches_global_counts():
    job=f.sample(14,1.3,9251)
    plain=s.run(job,3*s.local("count"),16,235)
    fixed=bp.run(job,bp.Policy(first=0,ticks=0,init=1.,gain=3.),16,235)
    np.testing.assert_array_equal(plain.words,fixed.words)
    np.testing.assert_array_equal(plain.info,fixed.info)
    b=bp.run(job,bp.Policy(),16,235)
    b.replay(job)
    assert (b.info[:,2]>0).all()
    with pytest.raises(ValueError):
        bp.run(job,bp.Policy(alpha=-1.),1,0)
