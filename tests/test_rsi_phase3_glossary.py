"""One SQL bit per writer decision. The learner starts at the same prior."""

from math import pi, sqrt

import numpy as np
import pytest

pytest.importorskip("scipy")
from research.llm_rsi.phase3 import glossary_check as check, sieve_law

t,ev = check.t,check.ev


def test_update_on_singular_word_kernel():
    rng = np.random.default_rng(4)
    z = rng.normal(size=(12,7))
    h = z@z.T
    d = rng.normal(size=(19,12))
    x = d@h
    answer = h-x.T@np.linalg.solve(.25*np.eye(19)+d@x.T,x)
    np.testing.assert_allclose(t.glossary(h,d),answer,atol=1.e-12)
    np.testing.assert_array_equal(t.glossary(h,d[:0]),h)
    with pytest.raises(ValueError):
        t.glossary(h,d,rate=0.)


def test_paid_precision_coefficient():
    # Fix expected proposals. Sensitivity and prevalence are constant.
    p0,a,cq = .075,.95,22.
    for rho in (.1,.6,.96):
        rates = []
        for p in (.125,.25,.5,.75,1.):
            f = p0*a*(1-p)/(p*(1-p0))
            cm = cq*(p0*a+(1-p0)*f)
            out = sieve_law.ratio(rho,p,0.)/cm**2
            assert out==pytest.approx(pi*rho*(p/(p+(1-p)*sqrt(1-rho)))**3/(cq*p0*a)**2)
            rates.append(out)
        assert np.all(np.diff(rates)>0)


def test_no_self_or_duplicate_across_and_inside_blocks():
    choices = np.full(6,-1)
    weights = np.array([[3,1,2,1,1,1],[3,1,0,0,0,0],
                        [3,2,0,1,0,1],[2,0,1,2,0,1]],float)
    assert t.choose(weights[:2],0,choices).tolist()==[2,0]
    assert t.choose(weights[2:],2,choices).tolist()==[1,0]
    with pytest.raises(ValueError):
        t.choose(np.ones((1,6)),1,choices)


def test_only_question_writer_reaches_pupil(monkeypatch):
    monkeypatch.setattr(t,"PUPIL",8)
    rng = np.random.default_rng(912)
    x,z = rng.normal(size=(30,5)),np.eye(30)
    labels = np.repeat(np.arange(6),5)
    panel = t.Panel(x,z,x@x.T*0,z)
    prior = t.Rule(z,np.eye(5))
    parent = (labels[:,None]==labels).astype(float)
    h,rec = t.ask(panel,labels,prior,.04,912,"pupil",parent)
    check.audit(rec,labels,912,.04)
    yes = np.flatnonzero(check.unpack(rec,"answers"))
    b = np.array(rec["questions"])[yes]
    np.testing.assert_array_equal(h[1].terms,t.glossary(z,z[yes]-z[b]))
    np.testing.assert_array_equal(h[1].context,t.s.train(x,yes,b))
    assert h[0] is prior and not np.allclose(h[1].terms,parent)
    assert rec["hits"]==[8]
    with pytest.raises(ValueError):
        t.ask(panel,labels,prior,0.,912,"near",parent)


def test_freezing_writer_keeps_learning_both_metrics():
    h = [t.Rule(i,10+i) for i in range(7)]
    for a,answer in [("fixed",(0,10)),("context",(0,15)),("stale",(3,15)),
                     ("live",(5,15)),("second",(2,15)),("fourth",(4,15))]:
        assert t.picker(a,h,5)[0]==t.Rule(*answer)
    assert t.picker("live",h,0)==t.picker("context",h,0)


def test_two_way_exchange_and_assignment():
    rng = np.random.default_rng(13)
    n = 4
    a = rng.normal(size=(8,n,n))
    choices = np.stack([[rng.permutation(n) for _ in range(3)] for _ in range(8)])
    cost = ev.quality(a,choices)
    for k,arr in enumerate(a):
        for r,c in enumerate(choices[k]):
            before = arr[np.arange(n),c].sum()
            losses = []
            for i,j in zip(*np.triu_indices(n,1)):
                edit = c.copy()
                edit[i],edit[j] = edit[j],edit[i]
                losses.append(before-arr[np.arange(n),edit].sum())
            assert cost[k,r]==pytest.approx(min(losses))
    seq = choices[:,0]
    ids = np.tile(np.arange(n),(len(a),1))
    assert ev.correct((choices[:,:1],ids[:,None]),seq).all()
    assert not ev.correct((choices[:,:1],ids[:,None]),np.roll(seq,1,axis=1)).any()


def test_gate_blocks_pass1_only_and_local_gap():
    vals = {k:{"hit":[.1]*3,"d":4} for k in (*check.trial.BARRIERS,"second","fourth","extra")}
    for g in range(7):
        vals[f"g{g}"] = {"hit":[.1+.02*g]*3,"d":4 if g<5 else 12,
                          "max_gap":.05,"false":.02}
    assert check.trial.gate(vals)["pass_all"]
    vals["g5"]["max_gap"] = .2
    vals["g6"]["hit"][2] = .09
    checks = check.trial.gate(vals)["checks"]
    assert not any(checks[k] for k in ("broad","margin","calibration"))
