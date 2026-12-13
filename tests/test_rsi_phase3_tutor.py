import json

import numpy as np
import torch as T

from research.llm_rsi.phase3 import tutor as r


def test_column_service_and_causal_targets():
    q = r.T.from_numpy(np.stack([r.t.law(k) for k in ("a","b")]))
    a = r.make_tests(9,q,5)
    assert a.graph.shape==(10,4,16,48,16)
    exact = r.designate(a.source,a.references,q)
    assert np.array_equal(exact,a.right)
    links = r.reveal(a.graph,exact)
    assert links[np.arange(10)[:,None],np.arange(4),a.word].all()
    for method in ("joint","separate"):
        assert np.array_equal(r.recover(links,method),a.word)
    fake = np.broadcast_to(np.arange(48)%16,(10,48))
    sample = r.reveal(a.graph,fake)
    for n,j in enumerate(fake):
        assert np.array_equal(sample[n],np.stack([a.graph[n,:,:,i,x]
                                                for i,x in enumerate(j)],-1))
    measured = r.teaching(a.source,a.targets,a.word)
    expected = []
    for i,x in enumerate(a.source):
        total = np.zeros((40,40))
        for j,z in enumerate(x,5*i):
            for field,y in zip(a.targets[j],a.word[j],strict=True):
                total += np.outer(z,field[y]-field.mean(0))
        expected.append(total)
    np.testing.assert_allclose(measured.numpy(),expected,atol=2e-6)


def test_forks_use_snapshot_for_student_and_teacher(monkeypatch):
    calls = {}
    initial = r.f.Edit(T.tensor([1]))
    states = dict.fromkeys((*r.ARMS,"early"),initial)
    archive = r.archive(json.loads(r.f.OUT.read_bytes()))
    def toy(student,teacher,arm,drills):
        calls[arm] = (student.theta,teacher,student.count)
        return r.f.Edit(student.theta+1,count=student.count+4),{}
    monkeypatch.setattr(r,"revise",toy)
    for g in range(3):
        r.step(g,states,archive,None)
        assert calls["First"][1].item()==min(g+1,2)
        assert calls["Live"][1].item()==g+1
        if g:
            assert calls["Fork1"][1].item()==2
            assert T.equal(calls["Fork0"][1],archive["G0"])
            for fork in ("Fork0","Fork1"):
                assert calls[fork][0] is calls["Live"][0]
                assert calls[fork][2]==g*4


def test_client_decisions_distinguish_growth_and_forks():
    from research.llm_rsi.phase3 import tutor_clients as clients
    ids = {}
    samples = [{"valid":[[n]]} for n in range(12)]
    ids["blank"] = 0
    for g in range(1,7):
        ids[f"Live.{g}"] = g
        if g>=2:
            ids[f"Fork0.{g}"] = g-1
            ids[f"Fork1.{g}"] = g-int(g in (3,6))
    for n,i in zip(("G0","G1","G3","G6","First6","Sep0","Sep6","First"),
                   (2,3,4,6,6,2,5,7),strict=True):
        ids[f"{n}.6"] = i
    report = clients.score(ids,samples)
    assert report["rising"]==list(range(1,7))
    assert report["forks"]==[3,6] and not report["recursive"]
    assert report["age"]==[True,True,True,False]
    assert report["joint"]==[False,True]


def test_public_reset_receipt():
    from hashlib import sha256
    from math import comb
    from research.llm_rsi.phase3 import tutor_clients as x
    raw = r.OUT.read_bytes()
    book = json.loads(raw)
    d = json.loads(x.OUT.read_bytes())
    assert d["fit"]==sha256(raw).hexdigest() and d["screen"]==x.score(d["ids"],d["rows"])
    history = book["history"]
    for i,row in enumerate(history,1):
        for k,e in row.items():
            assert e["count"]==4*i
            if k in ("Matrix","True"):
                continue
            hits = np.asarray(e["stats"])
            assert hits.shape==(4,3)
            assert np.all((hits>=0)&(hits<=[3072,256,64]))
            assert np.all(4*hits[:,2]<=hits[:,1])
        if i<=2:
            assert row["Live"]["theta"]==row["First"]["theta"]
        if i==2:
            assert row["Fork1"]["theta"]==row["Live"]["theta"]
    for result in d["rows"]:
        hit = np.array(result["valid"])
        assert hit.shape==(7,64) and 0<=hit.min()<=hit.max()<=16
        assert hit.sum()==result["hits"] and (hit>=np.array(result["preferred"])).all()
        for k,p in zip((1,4,16),result["pooled"],strict=True):
            assert abs(1-sum(comb(16-n,k) for n in hit.flat)/(hit.size*comb(16,k))-p)<1e-12
