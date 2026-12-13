"""Public headroom only. A fixed estimate can improve six times without a new recipe."""
import json
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import clinic as c
from .clinic_step import Calibration, UNIFORM, SOFT, CORRECT, COOL
from .domain import HERE

RUNG = (6, 9, 14, 22, 32, 48)
COUNT = 96
BOARD = (3,12,16)
KEY = 8001


def evaluate(key, truth, solvers, rungs=RUNG, batch=12):
    """Keep the generator separate from the immutable search and checker."""
    records = {name:[] for name in solvers}
    for m in rungs:
        by_name = {name:[] for name in solvers}
        for i in range(0,len(truth),batch):
            sl = slice(i,i+batch)
            token = (key,"client",m,i)
            board = c.generate(token,truth[sl],1,14,m,.82*m**(-2/13))
            for name,(w,method) in solvers.items():
                hits = c.solve(board,w[sl],token,method)
                by_name[name].extend(hits.ravel().tolist())
        for name in solvers:
            records[name].append(by_name[name])
    return {name:dict(c.summarize(rungs,hits),counts=hits) for name,hits in records.items()}


def benchmark():
    begin = perf_counter()
    u = c.labs(KEY,COUNT,24)
    calibration = Calibration(c.generate((KEY,"practice"),u,*BOARD))
    solvers = {"preferred":(u,"gap"),"product":(calibration.blank(),"product")}
    fit = {}
    for name,schedule in [("once",(UNIFORM,)),("soft",(SOFT,)*6),
                          ("residual",(CORRECT,)*6),("cool",COOL)]:
        w = calibration.blank()
        fit[name] = []
        for rule in schedule:
            w = calibration.step(w,rule)
            fit[name].append(float((w*u).sum(-1).mean()))
        solvers[name] = (w,"gap")
    solvers["other"] = (np.roll(solvers["residual"][0],1,axis=0),"gap")
    results = evaluate(KEY,u,solvers)
    files = ["clinic.py","clinic_step.py","clinic_screen.py","domain.py"]
    return dict(public=KEY, boards=BOARD,rungs=RUNG,labs=COUNT,seconds=perf_counter()-begin,
                fit=fit,results=results,sha256={f:sha256((HERE/f).read_bytes()).hexdigest()
                                               for f in files})


if __name__=="__main__":
    result = benchmark()
    with (HERE/f"clinic-{KEY}.json").open("x") as fd:
        json.dump(result,fd,separators=(",",":"),allow_nan=False)
        fd.write("\n")
    print(result["seconds"],result["fit"])
    for name,row in result["results"].items():
        print(name,row["hits"],row["pooled"],row["depth"])
