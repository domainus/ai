"""Crosswalk semantics, gradient pullback, operator equivalence and the sharp angle."""

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.linalg import expm_frechet, expm

from research.llm_rsi.phase3 import carry_rule as r, carry_trial as q
from research.llm_rsi.phase3.scope_validate import unpack


def test_two_independent_renames_and_sql():
    old, y = r.school("unit", [4], 8, 9)
    unshuffle = r.task.storage().argsort()
    a,b,x,z = (unshuffle[j] for j in (old.a,old.b,old.x,old.z))
    roles = r.task.enc.ALIASES
    assert all(len(np.unique(parts // roles))==16 for parts in np.hstack([a,b]))
    for prev, new in ((a,x),(b,z)):
        assert not (prev[:, None] == new[:,:,None]).any()
    eq = lambda x,a: (x[:,:,None]//roles == a[:,None]//roles)
    np.testing.assert_array_equal(r.join(eq(x,a).astype(float), eq(z,b).astype(float)), y)
    mask = np.unpackbits(np.arange(8,dtype=np.uint8)[:,None],axis=1,bitorder="little")[:,:3]
    obs, bits = r.answers(y, "sql", 0.)
    for k in range(8):
        assert np.all(r.task.sqlite_check(k, mask.T.astype(bool))==bits[y==k])
    assert np.all(np.isfinite(obs).sum(-1)==1)
    assert np.array_equal(obs.argmax(-1),y)
    with pytest.raises(ValueError):
        r.school(2, [1], 25, 1)


@pytest.mark.parametrize("eps",[0.,.04])
def test_full_chain_autograd(eps):
    torch = pytest.importorskip("torch")
    tables, target = r.school(("unit",2),[0],8,3)
    obs, _ = r.answers(target, "sql", eps)
    rng = np.random.default_rng(544)
    vectors = rng.normal(size=(r.task.enc.ALIASES*r.task.enc.ROLES, 6))*.3
    p = np.eye(6)+.1*rng.normal(size=(6,6))
    w = torch.tensor(p,requires_grad=True)

    def predict(old, new):
        support = torch.tensor(vectors[old])
        grad = support.transpose(-1,-2) @ (torch.eye(8,dtype=w.dtype)-1/8)
        return (12*torch.tensor(vectors[new]) @ (w @ grad)).softmax(-1)
    a = predict(tables.a,tables.x)
    b = predict(tables.b,tables.z)
    pr = a @ b.transpose(-1,-2)
    ll = (pr/pr.sum(-1,keepdim=True)*torch.tensor(obs).exp()).sum(-1).log().sum()
    ll.backward()
    np.testing.assert_allclose(r.gradient(p,vectors,(tables,obs)),w.grad.numpy(),atol=1.e-11)


def test_multiplier_and_commuting_case():
    rng=np.random.default_rng(11)
    for spread in (.01, 1., 5.):
        l = r.axis(rng.normal(size=(8,8)))*spread
        h = r.axis(rng.normal(size=l.shape))
        p = expm(l)
        desired = r.sym(p @ h)
        got = expm_frechet(l, r.direction(l,h), compute_expm=False)
        np.testing.assert_allclose(r.unit(got),r.unit(desired),atol=1.e-12)
        np.testing.assert_allclose(r.direction(l,r.unit(l)),r.unit(l),atol=1.e-12)
        np.testing.assert_allclose(r.direction(l+2*np.eye(8),h),r.direction(l,h),atol=1.e-12)


def test_angle_sharp_with_trace_zero():
    diag = r.unit(np.diag([-1.,1.]))
    off = r.unit(np.array([[0.,1.],[1.,0.]]))
    for gap in [0.,.5,2.,10.,40.]:
        log=np.diag([-gap/2,gap/2])
        m=r.multiplier(gap)
        h=r.unit(np.sqrt(m)*diag+off)
        y=r.direction(log,h)
        stats=q.t.statistics(log,h,y)
        assert stats["distance"] == pytest.approx(stats["maximum"],abs=1.e-13)
        assert (h*y).sum()==pytest.approx(2*np.sqrt(m)/(1+m))


def test_intervention_and_cost_matched_views():
    rng=np.random.default_rng(5)
    vectors=rng.normal(size=(6144,8))*.3
    panels,_=q.t.practice("suite",[4],6,.04)
    path, forks, live=q.t.walk(vectors,panels,"live")
    plain,_,_=q.t.walk(vectors,panels,"log")
    assert live["moves"][0]["distance"]<1.e-12
    assert np.linalg.norm(path[2]-plain[2])>1.e-4
    for g in q.t.SWAPS:
        for name in ("one","zero","back"):
            assert abs(np.linalg.norm(path[g]-forks[name+str(g)]))>1.e-7
    school,y=r.school("suite",[4],4,8)
    scores=q.ladder(vectors,[np.eye(8)],school)
    noise=rng.normal(size=(2,8,64,4,4))*.1
    scale=list(map(q.d.norm,scores))
    data=q.outcomes(scores,y,scale,noise,False)
    many=q.outcomes(scores,y,scale,noise,True)
    for key in ("ok","accept"):
        assert np.array_equal(unpack(data,key).reshape(8,16),unpack(many,key).reshape(8,64)[:,:16])
    aa,bb=[r.task.decode(z[:,None]+n[:,:16]) for z,n in zip(scores,noise,strict=True)]
    got=np.take_along_axis(bb.argsort(axis=-1),aa,axis=-1)
    assert np.array_equal(unpack(data,"ok").reshape(8,16),(got==y[:,None]).all(-1))
