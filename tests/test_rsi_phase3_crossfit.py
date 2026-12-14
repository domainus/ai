"""Small public checks. No embedding load and no trial keys."""

from itertools import permutations

import numpy as np
import pytest

pytest.importorskip("scipy")

from research.llm_rsi.phase3 import crossfit as c, crossfit_law as law, crossfit_trial as s
from research.llm_rsi.phase3 import crossfit_check as audit


def test_nonuniform_columns_require_weighted_second_moments():
    rng = np.random.default_rng(82)
    x,z = rng.normal(size=(2,3,2,5,9))
    w = c.balance(60*rng.normal(size=(3,2,5,5)))
    assert np.max(abs(w.sum(-2)-1))>.1
    t,h = c.scatter(x,z,w)
    for sign in (1,-1):
        delta = x[...,None,:]+sign*z[:,:,None]
        wanted = np.einsum("bvij,bvijd,bvije->bde",w,delta,delta)*9/20
        np.testing.assert_allclose(t+sign*h,wanted,atol=1.e-12)
    np.testing.assert_allclose(c.peers(t)[0],(t[1]+t[2])/2,atol=1.e-12)
    with pytest.raises(ValueError):
        c.peers(t[:1])


def test_gradient_and_self_reinforcement_for_every_order():
    rng = np.random.default_rng(83)
    x,z = rng.normal(size=(2,1,1,4,7))
    for order in permutations(range(4)):
        h = np.array(order)[None,None]
        m,b,p = law.hard(x,z,h,.3)
        d = rng.normal(size=m.shape)
        e = (d+d.T)*.5
        u = np.linalg.inv(m-b+.3*np.eye(len(m)))
        v = u@(m+b)@u
        def f(q):
            return law.potential(m,b+q*e,.3)
        assert (f(1.e-5)-f(-1.e-5))/2.e-5==pytest.approx((v*e).sum(),rel=2.e-6)
        path = law.ascent(x,z,h,h,.3)
        assert path["slack"]>=-1.e-8
        _,_,w = law.hard(x,z,h,1.e-6)
        np.testing.assert_array_equal(c.task.decode(x@w@c.tr(z)),h)


def test_finite_teacher_and_direction_free_features():
    rng = np.random.default_rng(84)
    x,z = rng.normal(size=(2,3,2,4,6))
    p = np.eye(6)
    h = rng.normal(size=(6,6))
    rotation = np.linalg.qr(h)[0]
    def inputs(a,b):
        return c.features(a,b,p,a@c.tr(b),a@c.tr(b))
    f1,f2 = inputs(x,z),inputs(x@rotation,z@rotation)
    np.testing.assert_allclose(f1,f2,atol=1.e-10)
    q = rng.integers(4,size=x.shape[:-1])
    y = rng.integers(2,size=q.size)
    r1,r2 = (c.fit([(c.lesson(f,q),y)],.04) for f in (f1,f2))
    assert r1.shape==(23,)
    np.testing.assert_allclose(r1,r2,atol=2.e-5)


def test_public_bits_end_to_end_once(monkeypatch):
    t = s.t
    monkeypatch.setattr(t,"TRAIN",70)
    rng = np.random.default_rng(85)
    v = rng.normal(size=(6144,10))
    v /= np.linalg.norm(v,axis=-1,keepdims=True)
    for eps in (0.,.04):
        book,log = t.visit(v,1,eps,None,None)
        for i,rec in enumerate(log):
            audit.transcript(rec,1,i,eps)
        assert len(book)==14 and len(c.fit(book,eps))==23
        assert np.isfinite(t.direct(v,[log])).all()
    masks = rng.random((40,16))<.5
    for j in range(16):
        np.testing.assert_array_equal(t.task.sqlite_check(j,masks),masks[:,j])
