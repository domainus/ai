from math import comb

import numpy as np
import pytest

from research.llm_rsi.phase3 import unique_teacher as t, unique_train as a, unique_reset as testbench


def test_paired_transcript_conditioning_and_brier_projection():
    # Enumerate the entire mixture on five columns. All hypotheses share one tape.
    secret=np.arange(1<<10,dtype=np.uint64)
    truth=secret[np.isin(np.bitwise_count(secret),t.SIZES)]
    weights=np.array([dict(zip(t.SIZES,t.WEIGHTS))[int(x).bit_count()]
                      /comb(10,int(x).bit_count()) for x in truth])
    b=t.Book.read("source")
    for tmax in (3,7,9):
        pack=t.Cases(5,tmax,truth,np.full(len(truth),123,dtype=np.uint64))
        traces=[pack.rollout(b,w) for w in (b.start,b.source_rule(22))]
        post,oracle,cross=(t.compare(pack,traces,m)[0] for m in ("posterior","strong","union"))
        rows=np.column_stack([tr.probes for tr in traces])
        _,ix=np.unique(rows,axis=0,return_inverse=True)
        ix=ix.ravel()
        for r,p in zip(oracle,post):
            want=np.bincount(ix,r*weights)/np.bincount(ix,weights)
            assert np.allclose(p,want[ix])
        def diff(y):
            return y[1]-y[0]
        d=diff(oracle)-diff(post)
        gap=diff(cross)-diff(post)
        assert abs(weights@(gap*d))<1e-12
        assert weights@((gap-d)**2)==pytest.approx(weights@(d*d+gap*gap))
    with pytest.raises(ValueError):
        t.grade(5,post,rows,"posterior",truth)
    with pytest.raises(ValueError):
        t.grade(5,post,rows,"strong")


def test_later_tests_change_only_contrast_labels():
    src=t.Book.read("source")
    b=t.Book.read("recipient")
    assert b.terms==src.terms and not np.array_equal(b.matrix,src.matrix)
    pack=t.cases("unit",256)
    for kind in ("posterior","strong"):
        x,y,r=t.lessons("unit",pack,b,src.start,kind)
        v,z,w=t.lessons("unit",pack,b,src.source_rule(22),kind)
        assert np.array_equal(v,x) and r["contrast"]==w["contrast"]
        assert np.any(y!=z)
        opts=t.candidates(b,b.start,[(x,y)])
        pick,info=t.jury(92,32,b,opts,kind)
        assert np.array_equal(pick,opts[info["chosen"]])
        for row in opts:
            assert row[0]==1 and np.linalg.norm(row[1:])<=1.000001
    assert r["calls"]<=256*2*20


def test_book_programs_and_matched_budgets():
    b=t.Book.read("source")
    z=np.random.default_rng(30).normal(size=(2,16,t.u.D))
    s=b.signals(z)
    for i in (0,11,22,31):
        expected=10*z[...,0]
        for c,(x,y) in t.screen.load()[i]:
            expected+=c*z[...,t.u.CUES.index(x)]*z[...,t.u.CUES.index(y)]
        assert np.allclose(10*(s[...,0]+s[...,i+1]),expected)
    plan=testbench.budget(testbench.COST)
    assert sum(n*t*64 for n,t in plan)==testbench.PER*64*22+a.K*(2*a.B+5*a.J)*20
    assert plan==[(744,32),(280,31)]
    with pytest.raises(ValueError):
        testbench.budget(testbench.COST+1)
    with pytest.raises(ValueError):
        testbench.budget(2*testbench.COST)
    for extra in (0,64):
        result=testbench.deploy(b,b.start,extra,4)
        assert len(result["rows"])==4
        assert all(sum(x["hist"])==4 for x in result["rows"])
        assert result["gap"]==pytest.approx(1-result["mean"][0])


def test_small_calibration():
    r=testbench.calibration(t.Book.read("source"),128)
    assert 0<r["excess_mse"]<1
    assert 0<r["conditional_mse"]<1
    assert 0<r["observed_mse"]<1
