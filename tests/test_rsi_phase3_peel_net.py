import json

import numpy as np
import torch

from research.llm_rsi.phase3 import peel_fit as f, breed_sql as s


def test_balanced_counts_and_decision():
    rng=np.random.default_rng(345)
    z=rng.normal(size=(64,56))
    count=f.net.design(rng.normal(size=(64,12,56)),z).sum(1)
    expected=12*f.net.ndtr(z)
    assert np.all((np.floor(expected)<=count)&(count<=np.ceil(expected)))
    net=f.net.Net()
    x=torch.randn(5,2,268)
    assert torch.equal(net(x),-net(-x))


def test_single_transcript_both_books_and_prefix_causality():
    bank=f.sql.school(1,56,[4,5,7])
    a=f.net.Agent(f.net.Net(),"g0")
    book=f.net.r.load("live")
    visited=[]
    def pay(v):
        visited.append(v.copy())
        return bank.score(v,"strong")
    record,x,word,z=f.net.collect(a,book,bank.tape,pay)
    assert len(visited)==4
    assert np.array_equal(np.concatenate(visited,1),record.queries)
    assert np.array_equal(record.inputs(book),x)
    alt=record.inputs(f.net.r.load("recipient"))
    assert not np.array_equal(alt,x)
    assert np.array_equal(alt.reshape(3,56,4,67)[...,-3:],x.reshape(3,56,4,67)[...,-3:])
    def rerun(v):
        visited.append(v.copy())
        return np.zeros((len(v),12)) if len(visited)==8 else bank.score(v,"strong")
    r2,y,_,_=f.net.collect(a,book,bank.tape,rerun)
    assert np.array_equal(record.queries,r2.queries)
    assert np.array_equal(x[...,:201],y[...,:201])
    assert np.array_equal(word,np.where(z==0,record.entry,z>0))


def test_labels_and_cost_and_replay():
    f.net.deterministic()
    bank=f.sql.school(44,56,[3,4,7,8]*4)
    book=f.net.r.load("live")
    class Instrument:
        tape=bank.tape
        def score(self,x,mode,client=False):
            calls.append((x.shape[1],client))
            return bank.score(x,mode,client)
    for mode in f.MODES:
        states=[]
        for _ in range(2):
            calls=[]
            agent=f.net.start(23)
            news,x=f.net.lessons(f.net.Agent(agent[0],"g0"),book,Instrument(),mode)
            assert calls==[(12,False)]*4+[(1,True)]*57
            wrong=bank.policy^s.mask(news.target)
            assert not (wrong&s.mask(news.count>0)).any()
            if mode=="strong":
                assert np.array_equal(s.mask(news.count>0),np.bitwise_or.reduce(bank.clients,axis=1))
            assert news.audit["after"]>=news.audit["before"]
            f.net.update(agent,news,x,24)
            states.append((json.dumps(news.audit),f.net.digest(*[a.numpy() for a in agent[0].state_dict().values()])))
        assert states[0]==states[1]


def test_npz_and_book_sources(tmp_path):
    h=f.hashes()
    actor=f.net.Agent(f.net.Net(),"vote")
    info=f.save("blind","test",actor,tmp_path)
    recovered=f.load("blind",dict(hashes=h,blind=dict(models=dict(test=info))),tmp_path)["test"]
    assert recovered.source=="vote"
    assert all(torch.equal(a,b) for a,b in zip(actor.net.parameters(),recovered.net.parameters(),strict=True))
    info["sha256"]="wrong"
    with np.testing.assert_raises(ValueError):
        f.load("blind",dict(hashes=h,blind=dict(models=dict(test=info))),tmp_path)

def test_fresh_panels_and_evaluator_shortcut():
    from research.llm_rsi.phase3 import peel_check as c
    reports=c.portfolios(120)
    assert (np.bitwise_count(reports)==8).all()
    assert (np.diff(np.sort(reports,axis=1),axis=1)!=0).all()
    bad=np.random.default_rng(0).random((120,64))<.36
    initial=s.mask(bad)
    known=np.zeros(120,np.uint64)
    for i in range(65):
        w,k=c.one(bad,np.tile(np.arange(64),(len(bad),1)),reports[:,:32])
        known|=k
        if np.array_equal(w,s.mask(bad)):
            break
        bad=w[:,None]&s.bits(64)!=0
    else:
        raise AssertionError("did not converge")
    assert np.array_equal((w,known),c.closure(initial,reports[:,:32]))
    a=c.sample(dict(flags=["01a7"]),False,reports)
    assert a["closure"]["remaining"]<=a["once"]["remaining"]


def test_new_pupil_and_sql():
    from research.llm_rsi.phase3 import peel_read as rr
    r=rr.r
    fresh=f.net.r.load("recipient")
    donor=f.net.r.load("live")
    lab=f.sql.school(111,56,[3,6]*8)
    bank=f.sql.school(94,64,r.LADDER*r.PER,r.TRIES)
    policy=f.net.Agent(f.net.Net(),"g0")
    model,proof=r.teach(policy,donor,fresh,lab,7,"blind")
    assert proof["certified"]>0
    row=r.solve(model,fresh,bank,"blind",3)
    hits=r.unpack(row["hits"])
    assert row["feedback"]==row["practice"]/(hits.size*16)
    days=[dict(index=i,scores={k:dict(recipient=row) for k in rr.ALL}) for i in range(r.DAYS)]
    tab=rr.stats(days,"recipient")
    assert tab["g6"]["p"][0]==hits.mean()/16
    assert np.isclose(tab["g6"]["p"][2],(hits!=0).mean())
    assert not rr.screen(tab,"recipient")["passed"]
    del days[1]["scores"]["g1"]
    with np.testing.assert_raises(ValueError):
        rr.stats(days,"recipient")
