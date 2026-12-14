from types import SimpleNamespace

import numpy as np
import pytest
import torch

from research.llm_rsi.phase3 import dock as d, dock_train as t, dock_trial as trial
from research.llm_rsi.phase3 import warehouse as wh, pallet as p


def test_lengths_and_solution():
    for n,h,s in [(1,3,0),(8,24,24),(16,48,24),(22,64,27),(24,32,16)]:
        raw, words, _ = wh.generate(313, 5, n, h, 3, s)
        examples = wh.unpack(raw)
        assert np.array_equal(raw, np.stack([e.words() for e in examples]))
        for e,word in zip(examples, words):
            assert e.length == h
            e.prefix(word)
        for dynamic in (True,False):
            r = d.run(raw, 134, tries=4, strong=True, dynamic=dynamic)
            for (i,j),size in np.ndenumerate(r.stats[..., 0]):
                examples[i].prefix(r.words[i,j,:size], finish=r.win[i,j])
                if r.win[i,j]:
                    assert size == h and r.stats[i,j,2] == -1
                elif r.stats[i,j,2] >= 0:
                    assert r.stats[i,j,2] <= size


def test_alarms_scores_and_conditioning():
    raw = t.batch(113, 80)
    a = d.run(raw, 100, tries=2, strong=True)
    b = d.run(raw, 100, tries=2)
    c = d.run(raw, 100, tries=2, trace=False)
    assert np.array_equal(a.words,b.words) and np.array_equal(c.words,b.words)
    assert np.array_equal(a.win,b.win) and np.array_equal(c.win,b.win)
    assert np.allclose(a.grad,b.grad) and np.allclose(a.ll,b.ll)
    assert (a.types >= 0).sum() < (b.types >= 0).sum()
    assert np.all((a.types >= -1) & (a.types < d.C))
    for r in (a,b):
        alarms = r.stats[...,2]
        l = np.where(alarms>0, alarms, r.stats[...,0]) * ~r.win
        assert np.array_equal(r.types>=0, np.arange(64)<l[...,None])
        i,j = np.where(l>0)
        assert max(r.types[i,j,l[i,j]-1]) < d.C//4
        b0, m = r.design(4)
        q = np.linspace(-1,1,d.C)
        penalty = np.where(r.types>=0, q[r.types], 0)
        direct = np.einsum("aijk,aijkd->ad", (r.win[...,None]-penalty).reshape(4,20,2,64),
                           r.grad.reshape(4,20,2,64,d.D))
        np.testing.assert_allclose(direct,b0+np.einsum("acd,c->ad",m,q),atol=1e-11)


def test_gradient_given_paths_and_meta_pullback():
    raw = t.batch(338, 24)
    v = np.random.default_rng(7).normal(size=d.D)
    eps = 1e-6
    mid = d.run(raw,337)
    a,b = [d.run(raw,337,d.START+x*v) for x in (eps,-eps)]
    assert np.array_equal(a.words,b.words)
    np.testing.assert_allclose((a.ll-b.ll)/(2*eps), mid.grad@v, atol=2e-8)
    u, m = mid.design(4)
    q = torch.zeros(d.C,dtype=torch.float64,requires_grad=True)
    y = torch.from_numpy(u)
    x = torch.from_numpy(m.transpose(0,2,1))
    def loss(vec):
        return t.delta(y,x,vec).sum()
    loss(q).backward()
    v = torch.linspace(0.,1.,d.C,dtype=torch.float64)
    torch.testing.assert_close(q.grad@v, (loss(q+eps*v)-loss(q-eps*v))/(2*eps))


def test_table_observations_and_control_gate():
    raw = t.batch(14,64)
    w = t.initial(31,2)
    head = SimpleNamespace(base=torch.zeros(d.C))
    u,m,_ = t.collect(raw,3,w,True)
    for arm in ("table","linear"):
        writer = t.Writer(head,arm,8)
        writer.teach(u,m,w,raw,555,True)
        assert writer.history[0].abs().max()==0 and writer.history[-1].abs().max()>0
    same = dict(rates=[.5,.6,.7])
    record = {"16":dict(blind={a:same for a in ["early",*[f"g{i}" for i in range(7)]]},
                        **{a:same for a in trial.FIXED})}
    assert not any(trial.screen(record,"blind")["gates"].values())


def test_bad_tracks():
    raw = t.batch(91,2)
    raw[0,3] = 88
    with pytest.raises(ValueError):
        d.run(raw,7)
    bad = p.Plan((1<<64)-1, 12, ((1, 2),)).words()
    bad[3] = 0
    with pytest.raises(ArithmeticError):
        d.run(bad[None,:],7)
