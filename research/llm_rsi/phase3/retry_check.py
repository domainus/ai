"""Public XOR check. Use the same independent trials for every candidate horizon."""

from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np

from . import retry_grid as grid, xor as x, xor_credit as c, xor_search
from .domain import HERE

KEY=9195
COUNT=1536
B=48
K=16
TESTS=(22,38,52,64)


def collect(h,pool,*,detail=False):
    a,keys,t,b=c.panel(KEY,9,h,COUNT,B)
    w=3*x.rule(a=1,b=-1,c=1,d=-1)
    def one(ix):
        if detail:
            length,path,steps,stats=c.trace(a[ix],keys[ix],w,t,steps=True)
            score=steps.sum(1)
        else:
            length,path,score=c.trace(a[ix],keys[ix],w,t)
        check=xor_search.replay(a[ix],path,np.zeros(len(ix),np.uint32))
        if not np.array_equal(check[:,0],length==t):
            raise ArithmeticError("gate replay")
        nodes=np.minimum(t,check[:,2]+1)
        if detail:
            return length==t,score,nodes,nodes+stats[:,:,0].sum(1)
        return length==t,score,nodes
    chunks=list(pool.map(one,np.array_split(np.arange(len(a)),48)))
    return tuple(np.concatenate(col).reshape(COUNT,b,*col[0].shape[1:]) for col in zip(*chunks))


def price(hit,score,nodes):
    result={}
    for name,unit in (("attempt",None),("node",nodes)):
        cost,m2,grad=grid.moments(hit,score,K,unit)
        risk=grid.curve(cost,m2,grad)
        split=[]
        for j in np.array_split(np.arange(len(hit)),8):
            split.append(grid.curve(cost[:,j],m2[:,j],grad[j]))
        diff=np.asarray(split)[:,7]-np.asarray(split)[:,0]
        result[name]=dict(mean_cost=cost.mean(1).tolist(),variance_times_cost=risk.tolist(),
                          best=int(np.argmin(risk))+K+1,delta_24_17=float(risk[7]-risk[0]),
                          block_se=float(diff.std(ddof=1)/np.sqrt(len(diff))))
    result["pass1"]=float(hit.mean())
    result["candidates"]=hit.size
    result["hits"]=int(hit.sum())
    result["visited_nodes"]=int(nodes.sum())
    return result


def main():
    start=perf_counter()
    rows={}
    with ThreadPoolExecutor(6) as pool:
        for t in TESTS:
            row=price(*collect(t,pool))
            rows[t]=row
            print(t,row["pass1"],[(row[u]["best"],row[u]["delta_24_17"],row[u]["block_se"])
                                  for u in ("attempt","node")],flush=True)
    out=dict(key=KEY,tasks=COUNT,retries=K,panel=B,wires=9,seconds=perf_counter()-start,rows=rows)
    with (HERE/f"retry-cost-{KEY}.json").open("x") as f:
        print(json.dumps(out,sort_keys=True,allow_nan=False),file=f)


if __name__=="__main__":
    main()
