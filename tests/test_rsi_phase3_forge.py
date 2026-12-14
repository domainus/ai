import numpy as np
import pytest

from research.llm_rsi.phase3 import forge as f, forge_lm as lm, forge_teach as t


def test_alphabets_and_parse():
    def key(s):
        return tuple(sum(x in a for x in s) for a in ("ab","c","de"))
    assert not set(map(key,f.SOURCE))&set(map(key,f.TARGET))
    raw="+4A-1D+2G-9N|"
    assert np.array_equal(lm.change(raw),[4,0,0,-1,0,0,2,0,0,0,0,0,0,-9,0,0])
    for bad in (raw[:-1],raw.replace("G","D"),raw.replace("N","Q")):
        with pytest.raises(ValueError):
            lm.change(bad)
    z=lm.edits(f.START,[raw])
    assert np.allclose(z[0],f.START) and np.allclose(np.linalg.norm(z,axis=1),np.sqrt(17))
    assert z[1,6]>0>z[2,6]


def test_same_judge_counterfactual_and_immediate_anchor():
    g="ab"
    bank=f.r.initial(g,9)
    z=lm.edits(f.START,t.random_lines(22,3))
    y,next_,d=t.contest(g,bank,522,2,[*z,f.START])
    assert next_[0]==next_[-1] and y[0]==y[-1]
    assert d["distinct"]<=17 and len(d["sizes"])==18
    assert np.allclose(y,100*(1-np.array(d["sizes"])/d["base"]))
    as_fixed=f.greedy(g,522,bank,f.START,2)[0]
    assert next_[0]==as_fixed and len(as_fixed)<=len(bank)+16


def test_deterministic_compiling_and_fixed_controls():
    b=f.r.initial("cd",9)
    x=f.opening("cd",10021,0,b,replay=True)
    assert x.replays and x.x.shape==(len(x.uses),16)
    for method in f.FIXED:
        a=x.slate(method)
        assert len(set(a))==f.SLOTS and min(a)>=0 and max(a)<len(x.uses)
    with pytest.raises(ValueError):
        x.apply("cd",(1,)*16)
