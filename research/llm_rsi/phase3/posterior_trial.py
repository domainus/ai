"""Unpaired probe noise on paired public topologies. No new training."""
from hashlib import sha256
import json
from math import log
from time import perf_counter

import numpy as np

from . import acquire, network as net, posterior as post, relations as rel
from .reach_trial import bits, search
from .domain import HERE, seed

KEY, LABS = 8151,6144
SOURCES = ("posterior.py","posterior_trial.py","POSTERIOR.md","reach_trial.py",
           "network.py","network.cpp","acquire.py","acquire.cpp","domain.py","relations.py",
           "acquire-teachers-8131.json")


def rank_probes(key,graph):
    rng = np.random.default_rng(seed("degree-independent",key))
    kinds = graph.kind.ravel()
    noise = np.empty((len(kinds),12),np.int16)
    cost = np.empty(len(kinds),np.int32)
    for i in range(0,len(kinds),128):
        sl = slice(i,i+128)
        point = rng.integers(16,size=(len(kinds[sl]),12),dtype=np.int16)
        sol,cost[sl] = search(net.draw(rng,point,16,net.DENSITY[kinds[sl]]),True,256)
        noise[sl] = np.where(sol<0,-1,sol^point)
    return noise.reshape(*graph.kind.shape,12),cost.reshape(graph.kind.shape)


def measure(key,graph,s,r):
    truth = np.random.default_rng(seed("degree-roles",key)).integers(
        16,size=(len(graph.kind),18,12),dtype=np.int16)
    truth[:,0] = 0
    errors,cost = rank_probes(key,graph)
    rows = np.arange(len(truth))[:,None]
    u,v = graph.endpoints.transpose(2,0,1)
    replies = np.where(errors<0,-1,errors^truth[rows,u]^truth[rows,v])
    lab = acquire.Lab(graph,s,r,replies[...,0]>=0)
    log,_ = lab.run(dict(rule="share"))
    fit,seen,paid = acquire.assemble(graph,replies,log)
    exact = ((fit==truth[:,1:7]).all(-1)&seen).sum(-1)
    return dict(actual=exact.tolist(),work=int(cost[paid].sum()),asked=int(paid.sum()),
                reported=int(seen.sum()),actions=sha256(log.tobytes()).hexdigest())


def upper(key,graph):
    errors,cost = net.receipts(("index-independent",key),graph.kind.ravel())
    residuals = bits(errors).reshape(graph.kind.shape)
    summary = post.census(graph.kind,residuals)
    ceiling = post.bounds(graph,residuals>=0,summary)
    return dict(census=summary,upper=ceiling.tolist(),scale=post.SCALE,simulated=int(cost.sum()),
                no_return=int((residuals<0).sum()))


def main():
    start = perf_counter()
    sources = {name:sha256((HERE/name).read_bytes()).hexdigest() for name in SOURCES}
    bank = json.loads((HERE/"acquire-teachers-8131.json").read_bytes())["bank"]
    s,r = (np.array([x[k] for x in bank]) for k in ("s","blind"))
    graph = rel.graph((KEY,"twin"),LABS)
    data = measure(KEY,graph,s,r)
    print("actual",sum(data["actual"])/LABS,flush=True)
    data.update(upper(KEY,graph))
    q = np.asarray(data["upper"])/data["scale"]
    evidence = post.evidence(data["actual"],q.tolist())
    data.update(public=True,key=KEY,labs=LABS,sources=sources,log_e=evidence,
                passed=evidence>=log(100),seconds=perf_counter()-start)
    print("conditional",q.sum(1).mean(),"log evidence",evidence,data["passed"],data["seconds"])
    with (HERE/f"posterior-{KEY}.json").open("x") as dest:
        json.dump(data,dest,separators=(",",":"),allow_nan=False)
        dest.write("\n")


if __name__=="__main__":
    main()
