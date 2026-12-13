"""Reset each laboratory and test the fitted teachers without revealing new client results."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import acquire as a, acquire_teach as t, network_client as client, relations as rel
from .domain import HERE

LABS = 256
KEY = 8132
DEST = HERE/f"acquire-reset-{KEY}.json"
CONTROLS = ("static","first","expert","path","share","greedy","G0","direct")


def programs(history):
    result = {k:dict(rule=k) for k in ("path","share","greedy")}
    result.update(G0=t.EASY)
    for i,row in enumerate(history,1):
        result[f"G{i}"] = row["self"]["program"]
        result[f"hand{i}"] = row["no_model"]
        for arm in ("static","first","expert"):
            result[f"vs_{arm}{i}"] = row["fork_"+arm]["program"]
    for arm in ("static","first","expert"):
        result[arm] = history[-1][arm]["program"]
    return result


def deployment(lab,receipts,cost,target,policy):
    log,conf = lab.run(policy)
    fitted,seen,used = a.assemble(lab.graph,receipts,log)
    exact = (fitted==target).all(-1)&seen
    record = dict(log=log.tolist(),measured=int(used.sum()),work=int(cost[used].sum()),
                  reported=int(seen.sum()),correct=int(exact.sum()),forecast=float(conf.sum()),
                  lost=int((seen&~exact).sum()),by_lab=exact.sum(1).tolist())
    return record,(fitted,seen,client.CAP)


def propose_name(est):
    fitted,seen,cap = est
    return sha256(fitted.tobytes()+seen.tobytes()+bytes([cap])).hexdigest()


def screen(rows,history):
    def at(name,i):
        return rows[name]["pooled"][i]
    def delta(start,name,i):
        return at(name,i)-at(start,i)
    top = [max(at(k,i) for k in CONTROLS) for i in range(3)]
    wins = [sum(delta(f"G{j}",f"G{j+1}",i)>0 for j in range(t.STEPS)) for i in (0,1)]
    end = f"G{t.STEPS}"
    margin = [at(end,i)-top[i] for i in range(3)]
    higher = rows[end]["depth"][0]>max(rows[k]["depth"][0] for k in CONTROLS)
    forks = {arm:[delta(f"vs_{arm}{j}",f"G{j}",0) for j in range(2,t.STEPS+1)]
             for arm in ("static","first","expert")}
    causal = all(sum(d>0 for d in forks[k])>=3 and sum(forks[k])>0
                 for k in ("static","first"))
    model = any(row["self"]["accepted"] and row["self"]["winner"]>0 for row in history)
    advance = (min(wins)>=3 and min(margin[:2])>=.02 and margin[2]>=0
               and higher and causal and model)
    return dict(wins=wins,margin=margin,higher=higher,forks=forks,causal=causal,
                model=model,advance=advance)


def main():
    clock = perf_counter()
    teachers = json.loads(t.LOCK.read_bytes())
    if teachers["key"]!=t.KEY or any(sha256((HERE/name).read_bytes()).hexdigest()!=sha
                                   for name,sha in teachers["sources"].items()):
        raise ArithmeticError("program source changed")
    graphs = rel.graph(KEY,LABS)
    words,msg,cost = rel.fixtures(KEY,graphs)
    target = words[:,1:7]
    paths,primary = {},{}
    empty = (np.zeros_like(target),np.zeros(target.shape[:2],bool),87)
    for mode,history in teachers["history"].items():
        lab = a.Lab(graphs,*t.channel(teachers["bank"],mode),msg[...,0]>=0)
        paths[mode] = {}
        for name,policy in programs(history).items():
            row,est = deployment(lab,msg,cost,target,policy)
            # Record all trajectories. Identical inputs share a single client replay.
            row["solver"] = propose_name(est)
            paths[mode][name] = row
            primary.setdefault(row["solver"],est)
        paths[mode]["direct"] = dict(solver=propose_name(empty))
    primary[propose_name(empty)] = empty
    print("client resets",len(primary),flush=True)
    outputs = client.evaluate(KEY,target,primary)
    gates = {}
    for mode,paths_mode in paths.items():
        selected = {k:outputs[v["solver"]] for k,v in paths_mode.items() if v["solver"] in outputs}
        gates[mode] = screen(selected,teachers["history"][mode])
        for name in [f"G{i}" for i in range(7)]+list(CONTROLS[:-2])+["direct"]:
            print(mode,name,np.round(selected[name]["pooled"],4),selected[name]["depth"][0])
        print(gates[mode])
    record = dict(key=KEY,labs=LABS,paths=paths,clients=outputs,gates=gates,
                  rungs=client.RUNGS,lock=sha256(t.LOCK.read_bytes()).hexdigest(),
                  passed=all(x["advance"] for x in gates.values()),seconds=perf_counter()-clock)
    with DEST.open("x") as dest:
        json.dump(record,dest,separators=(",",":"),allow_nan=False)
        dest.write("\n")


if __name__=="__main__":
    main()
