from itertools import product

import numpy as np
import pytest

from research.llm_rsi.phase3 import acquire as a, acquire_teach as teach, relations as rel


def lab(n=24):
    s = np.arange(8,0,-1)/8
    r = np.arange(7,-1,-1)/8
    return a.practice(9,n,s,r)


def test_replan_matches_scalar_and_assembles_only_acquired_words():
    x = lab()
    table = [dict(n=1,valid=s,sign=r) for s,r in zip(x.s,x.r,strict=True)]
    msg = np.broadcast_to(np.where(x.valid,3,-1)[...,None],(len(x.valid),44,12))
    for rule in a.RULES[:4]:
        log,conf = x.run(dict(rule=rule))
        h,w,ref = rel.plan(x.graph,msg,table,rule)
        fitted,seen,used = a.assemble(x.graph,msg,log)
        assert np.array_equal(ref,log)
        assert np.array_equal(fitted,h) and np.array_equal(seen,w)
        assert np.all((conf>=0)&(conf<=seen))
        altered = np.where(used[...,None],msg,14)
        assert np.array_equal(fitted,a.assemble(x.graph,altered,log)[0])


def test_terminal_advantage_and_invisible_future():
    x = lab(48)
    phases = np.tile([9,0,0],(48,1))
    log,values = x.run(teach.SHARE,phases)
    earlier = x.run(teach.EASY)[0][:,:9]
    for i,choices in enumerate(log):
        # With one measurement left only the immediate value matters.
        ok = choices>=0
        base = values[i,ok,-1]-values[i,ok,4]
        if ok.any():
            assert np.ptp(base)<1e-12
        assert not set(choices[ok])&set(earlier[i])
    initial = x.run(teach.EASY,np.zeros_like(phases))
    flipped = a.Lab(x.graph,x.s,x.r,~x.valid).run(teach.EASY,np.zeros_like(phases))
    assert np.array_equal(initial[0],flipped[0])
    assert np.array_equal(initial[1][...,:-1],flipped[1][...,:-1])
    assert not np.array_equal(initial[1][...,-1],flipped[1][...,-1])


def test_continuations_by_independent_python_intervention():
    x = lab(5)
    table = [dict(n=1,valid=s,sign=r) for s,r in zip(x.s,x.r,strict=True)]
    for policy in (teach.EASY,teach.SHARE):
        log,output = x.run(policy,np.zeros((5,3),int))
        for j,i in product(range(5),range(6)):
            edge = log[j,i]
            if edge<0:
                continue
            total = 0.
            pairs,kind = x.graph.endpoints[j],x.graph.kind[j]
            for ok in (0,1):
                tried = np.zeros(44,bool)
                seen = np.arange(18)==0
                conf = seen.astype(float)
                for t in range(10):
                    e = edge if not t else rel.next_edge(pairs,kind,seen,conf,tried,10-t,
                                                         x.s,x.r,6,policy["rule"])
                    if e<0:
                        break
                    tried[e] = True
                    if (x.valid[j,e] if t else ok):
                        u,v = pairs[e]
                        if seen[v]:
                            u,v = v,u
                        conf[v] = conf[u]*table[kind[e]]["sign"]
                        seen[v] = True
                p = x.s[kind[edge]]
                total += conf[1:7].sum()*(p if ok else 1.-p)
            assert total==pytest.approx(output[j,i,-1])


def test_fixed_fit_replay_and_guard():
    x = lab(128)
    phase = a.phases(3,len(x.valid))
    y,v = x.run(teach.EASY,phase)
    assert np.array_equal(y,x.run(teach.SHARE,phase)[0])
    rule = a.fit(y,v,teach.BASIC)
    assert np.array_equal(x.run(rule)[0],x.run(rule)[0])
    with pytest.raises(ValueError):
        x.run(dict(rule="fitted",terms=["AZ"],weights=[0]*17))
    with pytest.raises(ValueError):
        x.run(teach.EASY,np.full_like(phase,10))
    with pytest.raises(ArithmeticError):
        a.assemble(x.graph,np.zeros((128,44,12),int),np.zeros((128,10),int))


def test_secondary_productivity_check():
    from research.llm_rsi.phase3.acquire_audit import audit, classify
    assert classify(10,10,9,False)=="veto"
    assert classify(10,9,8,True)=="limited loss"
    result = audit()
    for name,steps in result.items():
        wins = [s["revision"] for s in steps if s["first"][1]=="productive"]
        assert wins==([5] if name=="strong" else [])
        assert steps[1]["first"][1]=="tie"
        assert steps[4]["model_effect"]==(209 if name=="strong" else 0)
