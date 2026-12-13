import numpy as np
import pytest

from research.llm_rsi.phase3 import unique_screen as s


def test_qwen_scores_reproduce_execution_and_attempts():
    for role in ("source","recipient"):
        book=s.load(role)
        cols=s.columns(book)
        for policy in book:
            assert len(policy)==4
            assert s.compile_rule(policy,cols).shape==(s.u.D+len(cols),)
        co=s.compile_rule(book[0],cols)
        truth=s.u.tasks(8403,9,3,4).repeat(16)
        t=s.u.run(9,truth,s.u.tape(4,64),11,co,products=cols,
                  edits=np.tile([0,-1],(64,1)))
        scores=10*t.features[:,:,0]
        for v,(a,b) in book[0]:
            i,j=s.u.CUES.index(a),s.u.CUES.index(b)
            scores+=v*t.features[:,:,i]*t.features[:,:,j]
        assert np.allclose(scores.max(1),scores[np.arange(len(t.chosen)),t.chosen])
        m=s.measure(9,truth,t)
        assert m["value"][0]==(truth==t.answer).mean()
    with pytest.raises(ValueError):
        s.menu.parse("+1BR"*4+"|")


def test_pass_estimator_on_one_hit():
    h=np.array([[True]+[False]*15,[False]*16])
    assert s.rates(h)["value"]==[1/32,1/8,1/2]
