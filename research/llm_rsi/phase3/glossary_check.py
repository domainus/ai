"""39B. Rebuild teachers and pupils. Check every rate and a deployment slice."""

import json
from types import SimpleNamespace

import numpy as np
from scipy.special import expit

from . import glossary_trial as trial
from .scope_validate import unpack

q,s,t,ev = trial.q,trial.s,trial.t,trial.ev


def audit(book,y,key,eps):
    b = np.array(book["questions"])
    a = np.arange(len(b))
    assert (b>=0).all() and (b<len(y)).all()
    assert len(set(zip(np.minimum(a,b),np.maximum(a,b))))==len(b)
    s.sql_check(y,a,b)
    bits = unpack(book,"answers")
    assert bits.shape == b.shape
    flips = np.random.default_rng(s.task.seed("gloss-coin",key)).random(len(b))<eps
    np.testing.assert_array_equal(bits,(y[a]==y[b]) ^ flips)


def deployment(item, key, model, inputs, extra, samples):
    x,z = (ev.normalized(raw,metric) for raw,metric in
           zip(inputs[:2],(model.context,model.terms),strict=True))
    saved = item["rows"]
    assert item==dict(**ev.summarize(saved),calibration=item["calibration"])
    for n,rec,board in zip(q.RUNGS,saved,samples,strict=True):
        m = 64 if extra else 16
        ok,accept = (unpack(rec,k).reshape(q.VENDORS,m) for k in ("ok","accept"))
        f = np.array([np.prod([(v-i)/(m-i) for i in range(k)])
                      for v in m-ok.sum(1).astype(int) for k in
                      ((4,16,64) if extra else (1,4,16))]).reshape(-1,3)
        np.testing.assert_allclose(1-f.mean(0),rec["hit"],rtol=0,atol=1.e-12)
        assert rec["false"]==float((accept*(1-ok)).mean())
        assert rec["gap"]==float(accept.mean()-ok.mean())
        # Deterministic spot check of two vendors per rung and arm.
        rows = np.random.default_rng(s.task.seed("gloss-audit",key,n)).choice(q.VENDORS,2,False)
        data = q.r.School(*(a[rows] for a in (board.data.a,board.data.b,board.data.x,board.data.z)))
        sample = SimpleNamespace(data=data,scale=tuple(a[rows] for a in board.scale))
        pair = ev.scores((x,z),model,sample)
        picks,features = ev.decode(pair,board.noise[:,rows,:m])
        np.testing.assert_array_equal(ok[rows],ev.correct(picks,board.y[rows]))
        np.testing.assert_array_equal(accept[rows],expit(features@item["calibration"])>=.5)


def verify(rec, inputs, boards):
    assert rec["code"]==trial.code()
    assert rec["keys"]==[t.SOURCE,t.RESET,t.CALIBRATE,t.DEPLOY]
    assert trial.forecast(rec)==rec["predictions"]
    eps = s.EPS[rec["mode"]]
    src,first = trial.learn(inputs,eps)
    reset,second = trial.transfer(inputs,eps,src)
    pooled,more = trial.retained(inputs,eps,first,second)
    assert first==rec["first"] and second==rec["second"] and more==rec["more"]
    for samples,folds,key in [(first,range(4),t.SOURCE),
                              (second,[5,6],t.RESET),(more["open"],[5,6],t.RESET)]:
        _,y = s.exercise(folds,key)
        for sample in samples.values():
            audit(sample,y,key,eps)
    for name,models in (("direct",src),("reset",reset),("pooled",pooled)):
        rows = rec[name]["scores"]
        assert set(rows)==set(models) | (set() if name=="pooled" else {"extra"})
        for k,item in rows.items():
            deployment(item,k,models["g0" if k=="extra" else k],inputs,k=="extra",boards)
        gate = trial.pooled_gate if name=="pooled" else trial.gate
        assert rec[name]["gate"]==gate(rows)
        print(rec["mode"],name,rec[name]["gate"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    data = t.inputs()
    cases = ev.panel(data[0],t.DEPLOY,q.VENDORS,7,64)
    for mode in s.EPS:
        result = json.loads(trial.path(mode).read_bytes())
        assert result["mode"]==mode
        verify(result,data,cases)
