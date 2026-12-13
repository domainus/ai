"""Public optimizer transfer. Check each derivative by perturbing the deployed objective."""

import numpy as np
import pytest

from research.llm_rsi.phase3 import curator as c, hyper as h, hyper_fit as f, hyper_reset as r


def tape():
    a = c.stream(17,5,8,6)
    x = c.Reports(a.left%4,a.right%4,a.features)
    return c.Tape(x,c.unit(np.arange(30.).reshape(5,6)+1))


def difference(loss,w):
    return np.array([(loss(w+d)-loss(w-d))/2.e-6 for d in np.eye(len(w))*1.e-6])


def test_both_derivatives_and_cross_terms():
    t = tape()
    w = np.array([1.,.3,.4,.7])
    g,H = h.stats(t,w)
    np.testing.assert_allclose(g,difference(lambda x:h.score(t,x),w),atol=1.e-9)
    M = np.array([[0.,1.],[2.,1.],[.5,.3],[.5,-2.]])
    u,A = h.stats(t,w,M)
    np.testing.assert_allclose(A,M.T@H@M,atol=1.e-13)
    np.testing.assert_allclose(u,M.T@g,atol=1.e-13)
    row = h.Design(w,M,t)
    for mode in ("strong","blind"):
        x = np.array([.2,-.1])
        d,m = row.derivative(x,mode)
        np.testing.assert_allclose(d,difference(lambda z:row.utility(z,mode),x),atol=1.e-9)
        assert np.linalg.eigvalsh(m).min()>=-1.e-12


def test_code_is_an_update_in_either_dimension():
    terms = ["XA1","YB5","ZC2","XD1","YE3"]
    for n in (5,128,256):
        g = np.arange(n,dtype=float)-n/2
        D = np.diag(np.arange(n)+1.)
        r0 = h.design(terms,g,D)
        np.testing.assert_allclose(r0,-h.design(terms,-g,D))
        np.testing.assert_allclose(r0,h.design(terms,5*g,7*D))
        np.testing.assert_equal(h.design(terms,g*0,D*0),np.zeros_like(r0))
        np.testing.assert_allclose(r0[:,0],h.normalized(g))
    with pytest.raises(ValueError):
        h.design(["BAD"],g,D)


def test_forks_use_identical_incoming_state_and_evidence():
    raw = tape()
    x = h.Episode(h.population(43,4,2),h.stats(raw,np.ones(4)),raw)
    menus = [["YB4","XC4","ZD2","XE3"]]*6
    for mode in ("strong","blind"):
        rows = f.run([[x]]*6,menus,mode)
        for g,row in enumerate(rows):
            if not g:
                assert row["live"]==row["fixed"]==row["first"]
            if g==1:
                assert row["live"]==row["first"]
            if g>=2:
                for arm in f.SWAPS:
                    assert row[arm]["scores"][0]==row["live"]["scores"][0]
        terms,book = r.codebook(dict(menus=menus,results={mode:rows}))
        assert all(len(terms)==len(v) for v in book.values())
        assert np.count_nonzero(book["G0"])==1


def test_reset_no_oracle_tape_and_replication():
    t,info = h.episode((32,0),p=256,active=12,support=2,check=0)
    assert info["review"] is None and t.check is None
    with pytest.raises(ValueError):
        t.compile(["XA1"]).derivative(np.array([.32]),"blind")
    a = c.stream(31,2)
    b = c.Reports(a.left%256,a.right%256,a.features)
    np.testing.assert_array_equal(a.combine(h.expand(t.truth)),b.combine(t.truth))
    scores = r.client(39,dict(G0=t.truth,oracle=t.truth))
    np.testing.assert_equal(scores["G0"][0],scores["oracle"][0])
    assert (scores["long"][0]>=scores["G0"][0]).all()
