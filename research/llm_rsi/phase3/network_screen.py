"""Measure the calibration channel, transfer headroom and fixed planner advantage."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import network as net, network_client as client, relations as rel
from .domain import HERE

COUNT = 128
STATIC = ("easy","greedy","path","share")


def simulate(key, table):
    batch = rel.graph(key,COUNT)
    words,observed,cost = rel.fixtures(key,batch)
    latent = words[:,1:rel.GOALS+1]
    estimates,details = {},{}
    extra = rel.QUERIES*net.LIMIT/(len(client.RUNGS)*client.ATTEMPTS)
    for name in STATIC:
        w,v,a = rel.plan(batch,observed,table,name)
        estimates[name] = w,v,client.CAP
        who = np.arange(len(w))[:,None]
        attempted = a>=0
        ids = a.clip(min=0)
        full = np.take_along_axis(batch.endpoints,ids[...,None],axis=1)
        ideal = words[who,full[...,0]]^words[who,full[...,1]]
        reply = observed[who,ids]
        arrived = attempted & (reply[...,0]>=0)
        correct = arrived & (reply==ideal).all(-1)
        details[name] = dict(actions=a.tolist(),asked=int(attempted.sum()),
                             branches=int(cost[who,ids][attempted].sum()),
                             answered=int(arrived.sum()),correct=int(correct.sum()),
                             estimated=int(v.sum()),matched=int(((latent==w).all(-1)&v).sum()),
                             signal=float((net.signs(w^latent).mean(-1)*v).sum(-1).mean()))
    estimates["direct"] = np.zeros_like(latent),np.zeros(latent.shape[:2],bool),client.CAP+int(np.ceil(extra))
    return details,client.evaluate(key,latent,estimates)


def supplied(key):
    u = np.random.default_rng(key).integers(16,size=(COUNT,rel.GOALS,net.SITES))
    estimates = {str(j):(u,np.broadcast_to(np.arange(rel.GOALS)<j,u.shape[:2]),client.CAP)
                 for j in range(rel.GOALS+1)}
    return client.evaluate(key,u,estimates)


def main():
    t = perf_counter()
    census = rel.summary()
    truth = supplied(8110)
    route,clients = simulate(8111,census)
    for name,x in clients.items():
        print(name,x["hits"],np.round(x["pooled"],4),x["depth"],flush=True)
    files = ("network.cpp","network.py","network_client.py","network_screen.py","relations.py",
             "clinic.py","domain.py")
    data = dict(probe_key=8101,supplied_key=8110,planning_key=8111,public=True,
                labs=COUNT,rungs=client.RUNGS,probes=census,route=route,clients=clients,
                ideal=truth,seconds=perf_counter()-t,
                sources={name:sha256((HERE/name).read_bytes()).hexdigest() for name in files})
    with (HERE/"network-8111.json").open("x") as dest:
        json.dump(data,dest,separators=(",",":"),allow_nan=False)
        dest.write("\n")
    print(data["seconds"])


if __name__=="__main__":
    main()
