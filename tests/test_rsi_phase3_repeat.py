import numpy as np
import pytest

pytest.importorskip("scipy")
from research.llm_rsi.phase3 import repeat_signal as f, repeat_trial as s

r=s.r


def test_orthogonal_blocks_and_reflection_invariance():
    rng=np.random.default_rng(11)
    h=np.stack([r.axis(x) for x in rng.normal(size=(5,8,8))])
    log=r.axis(rng.normal(size=(8,8)))
    vals, v = f.frame(log)
    a = f.parts(v.T@h@v, vals)
    np.testing.assert_allclose(sum(a),v.T@h@v,atol=1e-12)
    for i in range(3):
        for j in range(i):
            np.testing.assert_allclose((a[i]*a[j]).sum((-1,-2)),0.,atol=1e-12)
    q,_=np.linalg.qr(rng.normal(size=log.shape))
    w=f.filter_gradient(log,h[0],f.GAINS)
    np.testing.assert_allclose(q@w@q.T,f.filter_gradient(q@log@q.T,q@h[0]@q.T,f.GAINS),atol=1e-12)
    np.testing.assert_allclose(w,f.filter_gradient(-log,h[0],f.GAINS),atol=1e-12)
    with pytest.raises(ValueError):
        f.frame(np.zeros((8,8)))


def test_cross_products_and_gain_identity():
    rng=np.random.default_rng(77)
    h=np.stack([r.axis(x) for x in rng.normal(size=(7,5,5))+np.diag(np.arange(5))])
    a,b=f.energy(h)
    np.testing.assert_allclose(b,(h**2).mean(0))
    np.testing.assert_allclose(a,np.mean([x*y for i,x in enumerate(h) for j,y in enumerate(h) if i!=j],0))
    log=r.axis(rng.normal(size=(5,5)))
    d=f.inspect(log,h)
    for z in range(200):
        noise = rng.random(3)
        m = rng.random(3)
        t = m+noise
        w = rng.random(3)
        gain = np.sum(m*m/t) - (m@w)**2/(t@(w*w))
        v = np.sqrt(t)*w
        q = m/np.sqrt(t)
        assert gain==pytest.approx(np.sum((q-r.unit(v)*(q@r.unit(v)))**2))
    assert d["optimum"] >= d["shrink"]


def test_moment_counterexample_and_smoke():
    # One noisy panel can have negative estimated off-diagonal signal.
    h=np.eye(3)
    assert f.energy(np.stack([h,-h]))[0].sum()==-3
    rng=np.random.default_rng(543)
    x=rng.normal(size=(6144,10))*.2
    tasks,_=s.t.practice("test-operators",[2],2,.04)
    log=r.axis(rng.normal(size=(10,10)))
    for name in s.ACTIVE:
        w=s.fresh(x,tasks,log,name)
        assert np.linalg.eigvalsh(w).min()>0 and np.isclose((w*w).sum(),10)


def test_transport_at_receiver_and_sign_of_teacher():
    from scipy.linalg import expm, expm_frechet
    rng=np.random.default_rng(738)
    l=3*r.axis(rng.normal(size=(14,14)))
    h=r.axis(rng.normal(size=(14,14)))
    a=6*r.axis(rng.normal(size=(14,14)))
    got=f.transport(l,a,h)
    target=r.sym(expm(a)@h)
    p=expm(l)
    horiz=lambda d:r.unit(d-p*((p*d).sum()/(p*p).sum()))
    np.testing.assert_allclose(horiz(expm_frechet(l,got,compute_expm=False)),horiz(target),atol=1.e-12)
    np.testing.assert_allclose(f.transport(l,l,h),r.direction(l,h),atol=1.e-12)
    np.testing.assert_allclose(f.transport(0*l,a,h),r.axis(target),atol=1.e-12)
    np.testing.assert_allclose(r.direction(a,h),r.direction(-a,h),atol=1.e-12)
    assert np.linalg.norm(f.transport(l,a,h)-f.transport(l,-a,h))>.5
