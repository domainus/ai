"""Post-review sensitivity on the original key, with common samples across stopping rules."""

from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np

from . import retry_check as trial, retry_grid as grid, xor as x, xor_credit as c
from .domain import HERE


def main():
    r=json.loads((HERE/f"retry-cost-{trial.KEY}.json").read_bytes())
    data={}
    c.native()
    with ThreadPoolExecutor(6) as pool:
        for t in trial.TESTS:
            hit,score,nodes,work=trial.collect(t,pool,detail=True)
            row=r["rows"][str(t)]
            if int(hit.sum())!=row["hits"] or int(nodes.sum())!=row["visited_nodes"]:
                raise ArithmeticError("replay")
            old=grid.curve(*grid.moments(hit,score,trial.K,nodes))
            if not np.allclose(old,row["node"]["variance_times_cost"],rtol=1.e-10,atol=0):
                raise ArithmeticError("price replay")
            data[t]=dict(flags=int(work.sum()))
            w=x.rule(a=1,b=-1,c=1,d=-1)
            for name,s in (("all",score),("active",score[:,:,w!=0]),("slope",(score@w)[:,:,None])):
                block={}
                for d in (0,1,2):
                    z=grid.curve(*grid.moments(hit,s,trial.K,work,pilot=d))
                    block[d]=dict(best=int(np.argmin(z))+trial.K+1,
                                  loss=z.tolist())
                data[t][name]=block
                print(t,name,[(d,a["best"],round(min(a["loss"])/min(block[0]["loss"]),3))
                              for d,a in block.items()])
    with (HERE/f"retry-pilot-{trial.KEY}.json").open("x") as f:
        print(json.dumps(dict(key=trial.KEY,rows=data),sort_keys=True,allow_nan=False),file=f)


if __name__=="__main__":
    main()
