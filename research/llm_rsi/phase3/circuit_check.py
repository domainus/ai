"""39C. Recompute questions, fits and calibration. Check SQL and deployment slices."""

import json

import numpy as np

from . import circuit_trial as u, glossary_check as replay
from .scope_validate import unpack

s,t,q,c,ev = u.s,u.t,u.q,u.c,u.ev


def bits(row,y,coins):
    pairs = np.array(row["pairs"])
    assert pairs.shape==(len(coins),2) and pairs.dtype.kind in "iu"
    assert (pairs>=0).all() and (pairs<len(y)).all()
    a,b = pairs.T
    assert (a!=b).all() and len(set(zip(np.minimum(a,b),np.maximum(a,b))))==len(a)
    s.sql_check(y,a,b)
    yes = unpack(row,"answers").astype(bool)
    np.testing.assert_array_equal(yes,(y[a]==y[b]) ^ coins)
    return pairs,yes


def probes(books,eps,inputs):
    for j,(stage,folds) in enumerate((("source",range(4)),("pupil",[5]),("next",[6]),
                                       ("reduced",[6]))):
        key = u.KEYS[min(j,2)]
        ix,y = s.exercise(folds,key)
        codes = c.encode(inputs[1][ix])
        n = t.WIDTH+t.VERIFY if j else t.STEPS*t.BATCH
        tag = "reply" if j else "circuit-coin"
        coins = np.random.default_rng(s.task.seed(tag,key)).random(n)<eps
        for name,record in books[stage]["runs"].items():
            pairs,yes = bits(record,y,coins)
            rows = [codes[a]^codes[b] for a,b in pairs]
            if j and name!="raw":
                assert len(c.Space(rows[:t.WIDTH]))==t.WIDTH
            if name=="live":
                space = c.Space()
                for g,info in enumerate(record["steps"]):
                    prev = space.safe_rank
                    off = g*t.BATCH
                    for k in range(t.BATCH):
                        if k==info["checks"]:
                            assert space.safe_rank-prev==info["test_gain"]["attained"]
                        if yes[off+k]:
                            space.append(rows[off+k])
                    assert space.safe_rank==info["protected"]
        if j in (1,2):
            for group in books["open"].values():
                bits(group[j-1],y,coins)


def evaluate(data,inputs,cases,calibration):
    mode = data["mode"]
    assert data["code"]==u.code() and data["keys"]==u.KEYS
    heads,books,_ = u.learn(inputs,s.EPS[mode])
    assert data["books"]==books
    probes(books,s.EPS[mode],inputs)
    assert set(data["scores"])==set(heads)
    for stage,group in heads.items():
        rows = data["scores"][stage]
        assert set(rows)==set(group)|({"extra"} if "g0" in group else set())
        for name,item in rows.items():
            fit = group["g0" if name=="extra" else name].fit
            context = (ev.normalized(inputs[0],fit.context),ev.normalized(inputs[1],fit.terms))
            w = ev.calibrate(calibration,fit,context)
            np.testing.assert_allclose(w,item["calibration"],atol=1.e-10,rtol=0.)
            replay.deployment(item,stage+name,fit,inputs,name=="extra",cases)
    assert data["gates"]==u.screen(data["scores"])
    assert data["forecast"]==u.forecast(data["scores"],books,mode)
    print(mode,data["forecast"],data["gates"]["pass_all"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    inputs = u.gloss.inputs()
    boards = ev.panel(inputs[0],t.DEPLOY,q.VENDORS,7,64)
    cal = ev.panel(inputs[0],t.CAL,ev.N_CAL,4,1)
    for mode in s.EPS:
        result = json.loads(u.path(mode).read_bytes())
        assert result["mode"]==mode
        evaluate(result,inputs,boards,cal)
