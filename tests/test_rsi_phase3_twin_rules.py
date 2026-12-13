import json
from math import comb

import numpy as np

from research.llm_rsi.phase3 import twins as t, twins_learn as c, twins_transfer as v


def test_blind_receives_only_public_boards_and_opposite_labels():
    fit,j = c.panel("split-toy",1,True)
    assert all(isinstance(z,t.Practice) for side in fit.streams for z in side)
    runs = fit.run(t.ZERO)
    a = c.targets(fit,t.ZERO,2.,None)
    for i in range(2):
        assert np.array_equal(2*a[0,i],runs[1-i].matrix)
    exact = c.targets(fit,t.ZERO,1.,j)
    assert np.allclose(exact[0,0],j[0,0]) and np.allclose(exact[0,1],j[0,0])
    assert c.grade(fit,t.ZERO,exact) == np.mean(
        np.sum(c.predict(fit.queries,fit.matrices(t.ZERO))*
               (t.frame.RHO*fit.queries+t.SINE*(fit.queries@j)),axis=-1),dtype=float)
    assert np.allclose(2*c.grade(fit,t.ZERO,a)-c.grade(fit,t.ZERO,2*a),
                       c.grade(fit,t.ZERO,0*a))
    assert fit.scale(t.ZERO)>0
    codes = ["B1C2D3E4","A1"*4]
    rules = c.candidates(runs,a,codes)
    for code,r in zip(codes,rules,strict=True):
        features,values = [],[]
        for i,run in enumerate(runs):
            for ev in run.events:
                for x,b,u in zip(ev.inputs.x,t.right(ev,code),t.predictors(ev),strict=True):
                    features.append(u)
                    values.append(b@(x@a[0,i]))
        matrix = np.vstack([features,np.eye(4)])
        w = np.linalg.lstsq(matrix,np.r_[values,np.zeros(4)],rcond=None)[0]
        assert r["code"]==code and np.allclose(r["weight"],w.clip(0,1),atol=1e-6)


def test_uncalibrated_update_matches_installed_rule():
    stream = t.school("reset",t.law(330),1,n=3)
    solver = c.train(t.FIXED,[z for z,_ in stream])
    b,_,cost = t.solve(t.FIXED,stream)
    assert np.array_equal(b,solver.matrix)
    assert solver.branches==sum(r[-1] for r in cost)
    assert solver.hits==sum(r[0] for r in cost)
    assert not solver.events


def test_extra_search_exact_branch_caps_and_reuse():
    plain = v.STARTS*sum(v.caps("valid"))
    assert v.STARTS*sum(v.caps("direct"))==plain+v.PRACTICE
    assert v.COUNT*(v.STARTS*sum(v.caps("long"))-plain)==v.OFFLINE*v.PRACTICE
    row = {k:dict(program=t.ZERO) for k in (*c.LINEAGES,*v.SPLIT)}
    ids,rules = v.registry({"strong":[row]*c.STEPS})
    assert rules==[t.ZERO,t.FIXED] and ids["strong",2,"self"]==0
    data = v.deploy("no-growth",rules,count=2)
    data["rules"] = rules
    out = v.screen(ids,data,"strong")
    assert not out["passed"] and not out["growth"] and not out["productive"]
    for result in data["results"]:
        assert (np.array(result["valid"])>=np.array(result["preferred"])).all()
        assert sum(result["work"])<=2*plain


def test_model_and_counterfactual_menus():
    trace = dict(raw=[x+"| " for x in c.GRID[1:]])
    book = c.menus(0,0,trace)
    assert list(book.values())[0]==c.GRID
    assert book==c.menus(0,0,trace)
    for codes in book.values():
        assert len(codes)==7 and codes[0]==t.BASIC
        assert all(t.parse(z) for z in codes)


def test_public_tape_and_vetoes():
    record = json.loads(c.LOCK.read_bytes())
    assert len(record["tape"])==c.STEPS
    for mode,rows in record["history"].items():
        state = dict.fromkeys(c.LINEAGES,t.ZERO)
        for i,row in enumerate(rows):
            menus = c.menus(c.KEY,i,record["tape"][i])
            for name,res in row.items():
                menu = menus.get(name,menus["model"])
                assert [r["code"] for r in res["rules"]]==menu
                baseline = state.get(name,state["self"])
                best = int(np.argmax(res["scores"]))
                assert res["winner"]==best
                assert res["accepted"]==(res["scores"][best]>res["before"])
                assert res["program"]==(res["rules"][best] if res["accepted"] else baseline)
                assert len(res["checks"])==7
                assert res["fit"][1]<=2*c.FIT*v.PRACTICE
                for _,branches in [res["control"],*res["checks"]]:
                    assert branches<=2*c.JURY*v.PRACTICE
            if i<2:
                assert row["first"]==row["self"]
            if mode=="strong":
                assert row["old_grade"]==row["self"]
                assert row["old_source"]==row["fork_first"]
            state = {arm:row[arm]["program"] for arm in c.LINEAGES}


def numerators(hits):
    return np.array([sum(comb(16,k)-comb(16-int(h),k) for h in np.ravel(hits))
                     for k in (1,4,16)])


def test_strict_counts_ignore_float_tie():
    a,b = [numerators(np.repeat(x,64)) for x in
           ([12,9,5,4,1,0,0],[13,10,4,3,2,0,0])]
    assert b[0]>a[0] and b[1]==a[1]
