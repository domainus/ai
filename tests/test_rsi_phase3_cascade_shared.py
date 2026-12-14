"""The shared check sees every source reply at every depth, no student truth."""

import numpy as np
import pytest

pytest.importorskip("scipy")
from research.llm_rsi.phase3 import cascade_shared as b


def test_one_weight_fit_at_all_depths():
    rng = np.random.default_rng(34)
    x = rng.normal(size=(24,4))
    z = rng.integers(0,2,size=(24,8)).astype(float)
    m = b.c.menu(b.a.t.Panel(x,z,x@x.T,z@z.T),np.eye(8),4)
    rng = np.random.default_rng(101)
    labels = rng.random(96)<.2
    idx = rng.choice(len(m.left),len(labels),replace=False)
    answers = [dict(bits=b.q.pack(labels),indices=idx.tolist())]
    data = b.labels(answers)
    rows,design,target = b.bank([m],data)
    np.testing.assert_allclose(rows,b.f.offline([(m,None)],answers))
    assert design.shape==(576,25)
    np.testing.assert_array_equal(target,np.tile(labels,6))
    for i in range(6):
        z = b.c.propose(m,rows[:i])
        np.testing.assert_allclose(design[i*96:(i+1)*96],b.c.inspect(m,z)[idx])
    code = b.tie([m],data)
    for name in ("repeat","tied","second"):
        assert len(code[name])==6
        assert all(np.array_equal(code[name][0],v) for v in code[name])
    np.testing.assert_allclose(code["tied"][0],b.f.fit(design,target))
    w = b.fixed_only([m],data)[0]
    assert not w[13:].any()
    assert np.array_equal(b.c.propose(m,[w]),b.c.propose(m,[w]*2))
