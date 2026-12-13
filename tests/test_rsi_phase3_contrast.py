import numpy as np
import pytest

from research.llm_rsi.phase3 import contrast as c, contrast_fit as fit


def test_comparisons_and_units():
    p = c.panels(49, 4, 5)
    assert list(p) == list(c.CODES)
    for i,group in enumerate(p.values()):
        assert group.shape == (4,c.SOURCES,c.SIZES[i//3])
        assert np.max(np.abs(group)) <= np.sqrt(5)+1.e-6
    law = c.law(420)
    a = c.field(p, law)
    np.testing.assert_allclose(np.linalg.norm(a,axis=1), np.ones(4))
    assert c.tag(law) == c.tag(dict(reversed(list(law.items()))))
    assert c.tag(law) != c.tag(c.law(419))
    assert len(set(c.CODES.index(k)//3 for k in law))==6


def test_vector_report_and_fresh_measurement_identity():
    rng = np.random.default_rng(21)
    v,x,h,g = [c.unit(rng.normal(size=(3,n))) for n in (11,11,7,7)]
    e = rng.normal(size=(3,7,11))
    bank = g[:,:,None]*v[:,None,:]*np.sum(x*v,axis=1)[:,None,None]+c.NOISE*e
    got = c.observe(x, v, (g*h).sum(1), (h[:,:,None]*e).sum(1))
    np.testing.assert_allclose(got, (h[:,:,None]*bank).sum(1))
    residual = (bank*x[:,None,:]).sum(2)-g*np.square((x*v).sum(1))[:,None]
    np.testing.assert_allclose(residual, c.NOISE*(x[:,None,:]*e).sum(2))
    np.testing.assert_allclose(c.learn((8,),v,x,np.zeros(3),0),x)


def test_no_filter_changes_and_moment_pooling():
    f = c.classroom(("small",3), c.law(0), 3)
    paper, _ = f.teach({})
    np.testing.assert_array_equal(f.teach({})[0],paper)
    a = c.signal(f.quiz,paper)
    b = c.signal(f.quiz,2*paper)
    for k in c.CODES:
        np.testing.assert_allclose((a+b).gradient[k], 3*a.gradient[k], atol=1e-14)
        assert np.linalg.norm(a.block(k))<=1+1.e-12
        assert a.evidence(k)==pytest.approx(b.evidence(k))
    assert (a+b).power==pytest.approx(a.power*5)
    old = {"B": np.ones(c.SIZES[0]), "D":np.ones(c.SIZES[1])}
    new = fit.candidate(old,a,b,"CY")
    assert set(new)==set("CD") and set(old)==set("BD")
    np.testing.assert_allclose(new["C"], c.unit(a.gradient["C"]))


def test_blind_selects_without_oracle_or_training_so_far():
    f = c.classroom(("small",5), c.law(0), 3)
    paper, _ = f.teach({})
    a = c.signal(f.quiz,paper)
    opts = fit.greedy(a,a)
    state = fit.State({})
    first,row = fit.improve("blind", state,a,a,opts,f,paper)
    f.goal *= -1
    repeat,row2 = fit.improve("blind",state,a,a,opts,f,paper)
    assert c.tag(first.program)==c.tag(repeat.program)
    assert row["selected"]==row2["selected"]
    assert not state.program
    rejected,r = fit.improve("blind",state,a,a,opts,f,np.zeros_like(paper))
    assert not rejected.program and not r["accepted"]
