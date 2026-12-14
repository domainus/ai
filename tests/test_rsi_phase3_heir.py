"""Independent checks of fixed exposure, exact teacher cutoff and student fitting."""

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.special import expit
from research.llm_rsi.phase3 import heir_trial as trial

h = trial.h


def room():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(64,6))
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    words = rng.integers(2,size=(64,11)).astype(float)
    panel = trial.a.t.Panel(x,words,x@x.T,words@words.T)
    return h.c.menu(panel,np.eye(11),9),np.arange(64)%5


def test_replay_cannot_weaken_ridge():
    rng = np.random.default_rng(44)
    x = rng.normal(size=(100,5))
    y = x[:,0]>0
    a = h.learn([x],y)
    b = h.learn([x]*6,y)
    np.testing.assert_allclose(a,b,atol=1.e-8)
    c = h.learn([x,-x],y)
    np.testing.assert_allclose(c,0.,atol=1.e-9)
    with pytest.raises(ValueError):
        h.learn([x[:-1]],y)


def test_public_answers_and_teacher_invariance():
    m,y = room()
    clean,_ = h.observe([(m,y)],420,0.)
    blind,_ = h.observe([(m,y)],420,.04)
    i,bit = clean[0]
    assert len(set(i))==576 and np.array_equal(i,blind[0][0])
    assert np.array_equal(bit,y[m.left[i]]==y[m.right[i]])
    assert np.any(bit!=blind[0][1])
    p,log = h.source([m],clean)
    assert len({log["live"][k]["examples"] for k in range(h.K)})>1
    for g in [2,4,6]:
        blocks = [h.roll([m],clean,p[f"g{min(j,g)}"])[0] for j in range(h.K)]
        w = p["g6" if g==6 else f"stop{g}"]
        grad = sum(x.T@(np.tile(bit,6)-expit(x@w))/6 for x in blocks)
        np.testing.assert_allclose(grad,3*w,atol=2.e-6)
    # A teacher supplies the intermediate states even when the label source changes.
    x,t = h.roll([m],blind,p["g6"])
    assert np.array_equal(t,np.tile(blind[0][1],6))
    z = m.start
    for block in np.split(x,h.K):
        rows = h.c.inspect(m,z)
        np.testing.assert_array_equal(block,rows[i])
        z = rows@p["g6"]
    programs,_ = h.inherit([m],blind,p)
    np.testing.assert_allclose(h.f.fit(x,t),programs["g6"][0],atol=1.e-9)
    assert all(len(tape)==6 for tape in programs.values())
