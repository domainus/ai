import numpy as np
import pytest

from research.llm_rsi.phase3 import write_fit as f, write_rule as r, write_sql as w


def test_replay_and_exact_rollout():
    book=r.load("live")
    entry=r.tape(5,1,64)
    start=entry.initial[0]
    bank=w.school(15,52,[3,5,7])
    scorer=r.activate(start,book)
    answer,x,y=f.challenge(scorer,start,entry.noise,bank,book,"blind")
    assert np.array_equal(answer,f.read(scorer,start,x,y))
    assert np.array_equal(x[0],np.stack([f.decode(f.encode(z)) for z in x[0]]))
    assert x.shape==(1,48,64)
    assert np.array_equal(y[0,:2],w.grade(r.activate(x[0,:2],book),bank,"blind"))
    assert np.array_equal(x[0],f.challenge(scorer,start,entry.noise,bank,book,"blind")[1][0])


def test_scoring_and_fold():
    book=r.load("recipient")
    bank=w.school(14,56,[6,7,8])
    words=((bank.policy[:,None]&w.sql.bits(56))!=0)[:,None]
    assert np.all(bank.score(words,"blind",True)==1)
    assert np.all(bank.score(~words,"blind")==0)
    assert np.array_equal(bank.score(~words,"strong")[:,0],2.**-np.arange(6,9))
    rules=r.activate(r.tape(48,4,64).initial,book)
    for mode in f.MODES:
        deployed=w.planners(rules,bank,mode)
        for j,op in enumerate(rules):
            a,_,_=r.run(np.repeat(op[None],3,axis=0),bank.tape,lambda x:bank.score(x,mode))
            assert np.array_equal(a,deployed[:,j])


def test_no_fictitious_covariance_and_rank():
    u=r.tape(8,4,64)
    v=u.noise[:,:24]>0
    scores=np.repeat([[.1,.9]]*4,12,axis=1)
    assert np.all(r.estimates(v,scores)[:,:3]==0)
    y=np.broadcast_to(np.arange(12),(4,12))
    features=r.estimates(v[:,:12],y)
    assert np.allclose(features[:,0],features[:,2])
    assert np.allclose(features[:,0],features[:,4])


def test_no_instruction_keeps_input():
    u=r.tape(8,4,64)
    bits=np.zeros((4,64),bool)
    z=r.activate(bits,r.load("live"))
    a,x,_=r.run(z,u,lambda v:v.mean(2))
    assert np.array_equal(x,u.noise>0)
    assert np.array_equal(a,u.initial)
    with pytest.raises(ValueError):
        r.run(z,u,lambda v:np.zeros(1))


def test_fixed_controls_and_packed_sql():
    from research.llm_rsi.phase3 import write_reset as q, write_read as read
    a=r.tape(107,2,64).initial
    rules=r.activate(a,r.load("live"))
    scores=q.task(480,{"direct":rules,"recipient":rules[::-1]},"blind")
    payload=dict(records=[dict(scores=scores,lookup=[1,0,1])],lookup={"live":0,"fixed":1})
    assert read.stats(payload,"direct")=={k:v for k,v in read.stats(payload,"recipient").items()
                                            if k!="unedited"}
    assert scores["direct"][0]==scores["recipient"][1]


def test_no_feedback_at_start():
    for role in ("live","recipient"):
        code=r.load(role)
        a=r.tape(162,64,64)
        result,x,y=r.run(code,a,lambda z:z.mean(2))
        assert np.array_equal(x[:,:12],a.noise[:,:12]>0)


def test_merge_cannot_break_a_solved_report():
    from research.llm_rsi.phase3 import write_challenge as c
    for mode in f.MODES:
        leader,merged=c.direct(7,mode)
        assert all(int(b,17)>=int(a,17) for a,b in zip(leader,merged,strict=True))
    t=r.tape(62,2,64)
    seen=[]
    def score(x):
        seen.append(x.copy())
        return x.mean(-1)
    a,x,y=c.merge(t,score)
    assert len(seen)==4 and all(p.shape==(2,12,64) for p in seen)
    for row,vals,answer in zip(x,y,a,strict=True):
        lead=row[vals[:12].argmax()]
        diff=row[12:]^lead
        assert (diff.sum(1)==1).all() and diff.sum(0).max()==1
        assert np.array_equal(answer,lead|diff.any(0))


def test_prefixes_only_touch_nonzero_disagreements():
    from research.llm_rsi.phase3 import write_small as u
    start=np.array([1,0,0,1,1,0,0],bool)
    z=np.array([0,0,1,1,-2,-5,4])
    rows=u.prefixes(start,z,np.argsort(-abs(z)))
    assert np.array_equal(rows[0]^start,[0,0,0,0,0,0,1])
    assert np.all(rows[1:]==[1,0,1,1,0,0,1])
    assert np.array_equal(start,[1,0,0,1,1,0,0])
