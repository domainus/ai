import numpy as np
import pytest

pytest.importorskip("scipy")
from research.llm_rsi.phase3.scope_review import future_hull,h


def test_priced_hull_rare_miss():
    p=h.softmax(np.r_[60.,np.arange(15,0,-1)])
    assert h.price.hull(p)==[(0.,0.,0),(1.,1.,16)]
    assert future_hull(p)==[(0.,0.,0),(1.,1.,1)]
    miss=h.price.policy(p,1)
    assert max(miss.depths())==1
    assert miss.query(lambda mask: mask>>8&1,15) is None
    assert h.price.policy(p,16).query(lambda mask: mask>>8&1,15)==8
    assert max(h.price.policy(p,16).depths())==15
    assert future_hull(np.array([1.,0.]))[-1][-1]==2
    p=h.softmax(np.r_[40.,np.zeros(15)])
    assert [k for _,_,k in future_hull(p)]==[0,1]


def test_priced_hull_ordinary_rows():
    for p in np.random.default_rng(1).dirichlet(np.ones(16),size=50):
        assert future_hull(p)==h.price.hull(p)
