import itertools

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("torch")

from research.llm_rsi.phase3 import sample_proof as r, tilt, xor as x


def test_three_collectors_same_population_fit():
    rng = np.random.default_rng(9222)
    for _ in range(32):
        p, q, b = rng.dirichlet(np.ones(12), size=3)
        m = (p+q)/2
        z = np.log(q/p)
        a = p*q/m
        for source, d in (("mixed", m), ("active", q), ("passive", p)):
            assert np.allclose(d*np.exp(r.feedback(z,source)), a*a/q)
        assert np.allclose(m*np.exp(r.feedback(z,"pupil")), p)
        upper = p*p/m + .5*a*a*(1/b-1/q)
        assert (2*p*p/(p+b) <= upper+1e-12).all()
    z = np.arange(-1200, 1201, dtype=float)
    for name, cap in (("passive",1), ("mixed",32/27), ("active",4), ("pupil",2)):
        assert np.exp(r.feedback(z,name)).max() <= cap+1e-12


def test_full_update_and_pure_samplers():
    words = np.array(list(itertools.product((0,1),repeat=5)))
    rows = tilt.indices(words,[set() for _ in range(5)])
    rng = np.random.default_rng(9222)
    q0 = tilt.normalize(rng.normal(size=(5,2)))
    p = rng.dirichlet(np.ones(len(words)))
    q = np.exp(q0[rows,words].sum(1))
    m = (p+q)/2
    take = np.arange(0,32,3)
    s = tilt.Sampler(words[take],rows[take],np.log((p*q/m)[take]),q0)
    s.update(.2)
    new = np.exp(s.q[rows,words].sum(1))
    assert sum((2*p*p/(new+p))[take]) < sum((p*p/m)[take])


def test_trajectory_probabilities_and_validity():
    a = x.tight(9222,5,8,40)
    target = .2*r.p.demo()
    q = r.Proposal.start(.4*r.p.demo(),None)
    masks = [np.zeros(len(a),bool),np.ones(len(a),bool),np.arange(len(a))%2==0]
    base, alt, mixed = [r.rollout(a,8,target,q,9222,k) for k in masks]
    assert np.array_equal(mixed.trials.moves,np.where(masks[-1][:,None],alt.trials.moves,
                                                     base.trials.moves))
    assert np.allclose(mixed.ratios(),mixed.ratios((q,target)))
    start = a.copy()
    ratio = np.zeros(len(a))
    for t in range(8):
        j = mixed.trials.moves[:,t]
        on = j >= 0
        _, status, cues = x.inspect(start[on],True)
        rows = np.arange(on.sum())
        for w, sign in ((q.base,1),(target,-1)):
            logits = np.where(status==1,cues@w,-np.inf)
            ratio[on] += sign*tilt.normalize(logits)[rows,j[on]]
        nxt = start[on]
        x.step(nxt,j[on])
        start[on] = nxt
    assert np.allclose(mixed.ratios(),ratio)
    learner, stats = r.fit(mixed, q, r.feedback(ratio,"mixed"))
    assert stats["decisions"] == int(mixed.trials.hit.sum())*8
    assert np.linalg.norm(learner.extra) > 0
    assert not q.extra.any()
