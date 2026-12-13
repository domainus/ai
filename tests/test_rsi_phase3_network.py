"""Small independent DFS, calibration and readout checks. Public fixtures only."""
import json
import numpy as np
import pytest

from research.llm_rsi.phase3 import clinic, network as net, network_client as client
from research.llm_rsi.phase3 import relations, rollout_bypass


@pytest.mark.parametrize("width",[2,7,16,33,64])
def test_forward_search_matches_python(width):
    rng = np.random.default_rng(width)
    n,k = 12,6
    label = rng.integers(width,size=(n,k))
    masks = net.draw(rng,label,width,np.linspace(.1,.9,n))
    assert net.approved(masks,label[:,None]).all()
    parts = (masks[...,None]>>np.arange(width,dtype=np.uint64))&1
    assert np.array_equal(parts,parts.transpose(0,3,4,1,2))
    assert not parts[:,np.arange(k),:,np.arange(k),:].any()
    order = np.broadcast_to(np.arange(width),(n,1,k,width))
    priority = np.zeros((n,1,k),np.int16)
    for budget in (1,33,512):
        picks,steps = net.solve(masks,order,priority,budget)
        for j,row in enumerate(masks):
            target,cost = rollout_bypass.search(row.reshape(k*width,k),budget)
            assert steps[j,0]==cost
            assert picks[j,0].tolist()==(target or [-1]*k)
    with pytest.raises(ValueError):
        net.solve(masks,order*0,priority,512)


@pytest.mark.parametrize("bad",[[0,-1],[-1,0],[-2,-2],[0,2]])
def test_reject_malformed_partial_witness(monkeypatch,bad):
    def malformed(*args):
        args[-1][:] = 1
        args[-2][:] = bad
        return 0
    monkeypatch.setattr(net,"kernel",lambda:malformed)
    masks = net.draw(np.random.default_rng(3),np.zeros((1,2),int),2,1.)
    with pytest.raises(ArithmeticError):
        net.solve(masks,np.broadcast_to(np.arange(2),(1,1,2,2)),np.zeros((1,1,2),int))


def test_probe_mask_and_role_permutations():
    pairs = np.array([[[0,3],[1,3],[0,2],[1,2]]])
    batch = relations.Graphs(pairs,np.zeros((1,4),int),4,2)
    book = [dict(valid=10,n=10,sign=1.)]
    truth = np.random.default_rng(22).integers(16,size=(1,4,net.SITES))
    truth[:,0] = 0
    msg = truth[:,pairs[0,:,0]] ^ truth[:,pairs[0,:,1]]
    msg[:,2] = -1
    for method in ("path","greedy","easy","share"):
        trained,seen,a = relations.plan(batch,msg,book,method,4)
        assert seen.all() and np.array_equal(trained,truth[:,1:3])
        used = a[a>=0].tolist()
        assert len(set(used))==len(used)
        msg[:,1] ^= 1
        alt,_,b = relations.plan(batch,msg,book,method,4)
        assert np.array_equal(a,b) and not np.array_equal(trained,alt)
        msg[:,1] ^= 1
    seen = np.array([[True,False]])
    rank = client.ranker(truth[:,1:3],seen)
    truth[:,2] ^= 15
    assert np.array_equal(rank,client.ranker(truth[:,1:3],seen))
    assert not client.ranker(truth[:,1:3],np.zeros_like(seen)).any()


def test_fixed_planner_recomputes_after_timeout_and_values_future():
    pairs = [(0,2),(1,2),(0,1)]
    kind = [0,0,1]
    known = [True,False,False]
    conf = np.array([1.,0.,0.])
    rate,sign = [1.,.7],[1.,.9]
    def choice(left,used=(False,False,False)):
        return relations.next_edge(pairs,kind,known,conf,used,left,rate,sign,1,"path")
    assert choice(2)==0 and choice(1)==2 and choice(2,[True,False,False])==2


def test_network_public_recount():
    data = json.loads((net.HERE/"network-8111.json").read_bytes())
    for results in (data["ideal"],data["clients"]):
        for v in results.values():
            count = clinic.summarize(data["rungs"],v["counts"])
            assert count=={name:v[name] for name in count}
            assert v["spent"]<=v["attempts"]*v["cap"]
    assert data["probes"][-1]["valid"]==808 and data["probes"][-1]["exact"]==6
    for name,record in data["route"].items():
        assert record["asked"]==sum(i>=0 for a in record["actions"] for i in a)
        assert record["branches"]<=record["asked"]*net.LIMIT
        assert data["clients"][name]["hits"]>data["clients"]["direct"]["hits"]
