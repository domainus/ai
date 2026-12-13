"""A changed probe order against an all-walk upper bound. One paired public screen."""
from hashlib import sha256
import json
from math import log
from time import perf_counter

import numpy as np

from . import network as net, relations as rel, acquire, reach
from .domain import HERE, seed

KEY, LABS, CHUNK = 8141, 4096, 64
SOURCES = ("reach.py","reach_trial.py","REACH.md","network.py","network.cpp",
           "relations.py","acquire.py","acquire.cpp","domain.py","acquire-teachers-8131.json")
ARMS = ("index","degree","extra")


def bits(words):
    if words.dtype.kind!="i" or words.shape[-1]!=12:
        raise ValueError("word")
    failed = (words==-1).all(-1)
    if not (failed|((words>=0)&(words<16)).all(-1)).all():
        raise ValueError("malformed reply")
    return np.where(failed,-1,(words.astype(np.int64)<<(4*np.arange(12))).sum(-1))


def search(masks,rank,cap):
    n,k,m,_ = masks.shape
    if rank:
        degree = np.bitwise_count(masks).sum(-1,dtype=np.int32)
        order = np.argsort(-degree,axis=-1,kind="stable")[:,None]
    else:
        order = np.broadcast_to(np.arange(m),(n,1,k,m))
    solution,cost = net.solve(masks,order,np.zeros((n,1,k),np.int32),cap)
    return solution[:,0],cost[:,0]


def probes(key,kinds,clock):
    n = len(kinds)
    rng = np.random.default_rng(seed("reach",key))
    noise = {name:np.empty((n,12),np.int16) for name in ARMS}
    cost = {name:np.empty(n,np.int32) for name in ARMS}
    for i in range(0,n,128):
        sl = slice(i,i+128)
        point = rng.integers(16,size=(len(kinds[sl]),12),dtype=np.int16)
        masks = net.draw(rng,point,16,net.DENSITY[kinds[sl]])
        for name in ARMS:
            start = perf_counter()
            sol,num = search(masks,name=="degree",512 if name=="extra" else 256)
            clock[name] += perf_counter()-start
            noise[name][sl] = np.where(sol<0,-1,sol^point)
            cost[name][sl] = num
    if (not np.array_equal(noise["index"],np.where(
            cost["extra"][:,None]<=256,noise["extra"],-1)) or
            not np.array_equal(cost["index"],cost["extra"].clip(max=256))):
        raise ArithmeticError("search prefix")
    return noise,cost


def screen(key,count,s,r,clock):
    graph = rel.graph(key,count)
    n,e = graph.kind.shape
    truth = np.random.default_rng(seed(key,"roles")).integers(16,size=(n,18,12),dtype=np.int16)
    truth[:,0] = 0
    noise,cost = probes(key,graph.kind.ravel(),clock)
    u,v = graph.endpoints.transpose(2,0,1)
    rows = np.arange(n)[:,None]
    target = truth[rows,u]^truth[rows,v]
    results = {}
    for name in ARMS:
        z = noise[name].reshape(n,e,-1)
        replies = np.where(z<0,-1,z^target)
        lab = acquire.Lab(graph,s,r,replies[...,0]>=0)
        actions,_ = lab.run(dict(rule="share"))
        fit,seen,paid = acquire.assemble(graph,replies,actions)
        exact = ((fit==truth[:,1:7]).all(-1)&seen).sum(1)
        upper = np.array([reach.ceiling(edges,err) for edges,err in
                          zip(graph.endpoints,bits(z),strict=True)])
        if ((exact>upper[:,1])|(upper[:,1]>upper[:,0])|(upper[:,2]>upper[:,1])).any():
            raise ArithmeticError("impossible path")
        work = (paid*cost[name].reshape(n,e)).sum(1)
        results[name] = np.column_stack([upper,exact,seen.sum(1),paid.sum(1),work])
    return results


def main():
    sources = {name:sha256((HERE/name).read_bytes()).hexdigest() for name in SOURCES}
    bank = json.loads((HERE/"acquire-teachers-8131.json").read_bytes())["bank"]
    s,r = (np.array([x[k] for x in bank]) for k in ("s","blind"))
    clock = {name:0. for name in ARMS}
    # Pay the one-time compiler cost outside search timings.
    net.kernel()
    acquire.kernel()
    start = perf_counter()
    results = {arm:[] for arm in ARMS}
    for i in range(0,LABS,CHUNK):
        for name,value in screen((KEY,i),min(CHUNK,LABS-i),s,r,clock).items():
            results[name].extend(value.tolist())
        if (i+CHUNK)%1024==0:
            print(i+CHUNK,flush=True)
    diff = [a[4]-b[1] for a,b in zip(results["degree"],results["index"],strict=True)]
    evidence = reach.log_evidence(diff)
    record = dict(key=KEY,labs=LABS,sources=sources,results=results,log_e=evidence,
                  margin=sum(diff)/LABS,passed=evidence>=log(100),clock=clock,
                  fields=["reachable","walk","clean","rank","exact","reported","queries","branches"],
                  seconds=perf_counter()-start)
    print({name:np.mean(x,axis=0).round(5).tolist() for name,x in results.items()})
    print(record["margin"],evidence,record["passed"],record["seconds"])
    with (HERE/f"reach-{KEY}.json").open("x") as dest:
        json.dump(record,dest,separators=(",",":"),allow_nan=False)
        dest.write("\n")


if __name__=="__main__":
    main()
