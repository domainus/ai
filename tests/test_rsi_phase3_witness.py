import numpy as np
import pytest

from research.llm_rsi.phase3 import witness as w


def test_long_attempt_recreates_shorter_ones():
    m = w.t.law("demo-fixture")
    z,_ = w.t.exercise("demo-test",m,16)
    for b in (np.zeros_like(m),m):
        path,used = w.prove(z,b,w.CAPS[-1])
        for k in w.CAPS[:-1]:
            actual,effort = w.prove(z,b,k)
            np.testing.assert_array_equal(actual,np.where((used<=k)[:,None],path,-1))
            np.testing.assert_array_equal(effort,np.minimum(used,k))


def test_empty_and_full_classroom():
    m = w.t.law(172)
    z,a = w.t.exercise(173,m,32)
    x = z.x[None]
    b = w.evidence(z.x,z.field,a)[None]
    empty = w.teach(x,b,np.zeros((1,32),bool))
    np.testing.assert_array_equal(empty,0.)
    full = w.teach(x,b,np.ones((1,32),bool))
    assert (full[0]*m).sum()>0
    a[1,3] = -1
    with pytest.raises(ValueError):
        w.evidence(z.x,z.field,a)


def test_count_control():
    x = np.array([[1,0,1,1,1],[0,1,0,0,0],[0,0,0,1,1]],bool)
    np.testing.assert_array_equal(w.first(x,np.array([2,0,1])),
                                  [[1,0,1,0,0],[0,0,0,0,0],[0,0,0,1,0]])
