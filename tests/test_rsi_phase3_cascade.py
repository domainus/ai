"""40A. Direct graph calculations, removed-row fits and curriculum interventions."""

import numpy as np
import pytest

pytest.importorskip("scipy")
from research.llm_rsi.phase3 import cascade_trial as u

s,t,c,f = u.s,u.t,u.c,u.fit


def room(n=19):
    rng = np.random.default_rng(41)
    x = rng.normal(size=(n,5))
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    words = rng.integers(2,size=(n,8)).astype(float)
    z = words/np.maximum(1,np.linalg.norm(words,axis=1,keepdims=True))
    v = rng.normal(size=(8,4))
    panel = t.Panel(x,words,x@x.T,z@z.T)
    return c.menu(panel,v@v.T,4)


def test_paths_do_not_count_the_edge_itself():
    m = room()
    p = np.linspace(.05,.95,len(m.left))
    out = c.paths(m,p)
    matrix = np.zeros((len(m.room.z),)*2)
    matrix[m.left,m.right] = matrix[m.right,m.left] = p
    for i,(a,b) in enumerate(zip(m.left,m.right,strict=True)):
        joint = sum(matrix[a,j]*matrix[b,j] for j in range(len(matrix)) if j not in (a,b))
        ids = np.where(m.types==m.types[i])[0]
        other = sum(p[j] for j in ids if j!=i)
        expected = [joint,np.sqrt(joint),*sorted([matrix[k].sum()-p[i] for k in (a,b)]),
                    np.log1p(other),other/len(ids)]
        np.testing.assert_allclose(out[i],expected,atol=1.e-13)


def test_exact_deletion_even_for_singular_word_kernel():
    m = room()
    p = np.linspace(.01,.99,len(m.left))
    all_rows = c.geometry(m,p)
    for i,d in enumerate(m.diff):
        excluded = np.delete(m.diff*p[:,None]**2,i,axis=0)
        h = t.glossary(m.origin,excluded)
        assert all_rows[i,2]==pytest.approx(d@h@d,abs=1.e-10)
        assert all_rows[i,1]<=all_rows[i,2]+1.e-10


def test_fixed_and_live_share_first_tape_then_can_disagree():
    m = room(48)
    with pytest.raises(ValueError):
        f.fresh(m,m.start,"live",np.arange(len(m.left)-1),77,0,0)
    first = f.fresh(m,m.start,"live",[],77,0,0)
    np.testing.assert_array_equal(first,f.fresh(m,m.start,"fixed",[],77,0,0))
    next_z = 20*np.sign(m.start)
    a = f.fresh(m,next_z,"live",list(first[:5]),77,0,1)
    b = f.fresh(m,next_z,"fixed",list(first[:5]),77,0,1)
    assert set(first[:5]).isdisjoint(a) and set(a)!=set(b)


def test_optimizer_and_code_only_reset():
    m = room()
    x = c.inspect(m,m.start)
    y = m.left%3==0
    w = f.fit(x,y)
    assert w.shape==(25,)
    p = 1./(1+np.exp(-x@w))
    assert np.linalg.norm(x.T@(p-y)+f.PRIOR*w)<1.e-6
    alt = room(15)
    z = c.propose(alt,[w,w])
    np.testing.assert_allclose(z,c.inspect(alt,c.inspect(alt,alt.start)@w)@w)
    model,i = c.teach(alt,z,12)
    assert len(np.unique(i))==12
    np.testing.assert_allclose(model.terms,t.glossary(alt.origin,alt.diff[i]))


def test_arbitrary_passive_fit_can_veto_growth():
    arms = set(u.GENERATIONS+u.BASE+u.OPEN+u.CUT)
    def record(v):
        return dict(d=0,max_gap=.01,hit=[v]*3,gap=0.,false=0.,greedy=v,
                    rows=[dict(hit=[v]*3)]*len(u.q.RUNGS))
    rows = {k:record(.3) for k in arms}
    books = {k:dict(precision=.8) for k in arms}
    for i,k in enumerate(u.GENERATIONS):
        rows[k] = record(.32+.05*i)
        books[k]["precision"] = .8+i*.02
    scores,lessons = ({"0":data,"1":data} for data in (rows,books))
    assert u.judge(scores,lessons)["passed"]
    rows["batch_random"] = record(.65)
    bad = u.judge(scores,lessons)
    assert bad["gates"]["growth"] and not bad["gates"]["collection"] and not bad["passed"]
