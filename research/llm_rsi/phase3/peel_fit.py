"""Public training. Freeze every learner before examining fresh installations."""

from copy import deepcopy
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from . import peel_net as net, write_sql as sql
from .domain import HERE,seed

KEY=9071
MODES=("strong","blind")
PATHS=("live","static","first","flat","sharp","vote")
SWAPS=("zero","one","probes","reader","rewind")
ROUNDS=6
FIT=(3,4,5,6,7,8)*64
OUT=HERE/f"peel-fit-{KEY}.json"
CACHE=HERE.parent/"artifacts"/"phase3"/str(KEY)
CODE=("peel","peel_net","peel_fit","write_rule","write_sql","write_menu","breed_sql","domain")


def hashes():
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in
            [net.r.writer.OUT,*[HERE/f"{n}.py" for n in CODE]]}


def save(mode,name,policy,folder):
    path=folder/f"{mode}-{name}.npz"
    with path.open("xb") as stream:
        np.savez(stream,**{k:v.numpy() for k,v in policy.net.state_dict().items()})
    return dict(source=policy.source,sha256=sha256(path.read_bytes()).hexdigest())


def load(mode,data,folder=CACHE):
    if data["hashes"]!=hashes():
        raise ValueError("code drift")
    policies={}
    for name,info in data[mode]["models"].items():
        state=net.Net()
        path=folder/f"{mode}-{name}.npz"
        if sha256(path.read_bytes()).hexdigest()!=info["sha256"]:
            raise ValueError("checkpoint")
        with np.load(path,allow_pickle=False) as a:
            state.load_state_dict({k:torch.from_numpy(v) for k,v in a.items()})
        policies[name]=net.Agent(state,info["source"])
    return policies


def fit(mode,folder=CACHE):
    book=net.r.load("live")
    begin=perf_counter()
    models={}
    history=[]
    initial=net.start(seed(KEY,"init"))
    states={path:deepcopy(initial) for path in PATHS}
    zero=net.Agent(initial[0],"g0")
    snapshots=[zero]
    for name,source in (("g0","g0"),("hand","sharp"),("committee","vote")):
        models[name]=save(mode,name,net.Agent(initial[0],source),folder)
    logs=[]
    for g in range(1,ROUNDS+1):
        bank=sql.school(seed(KEY,"install",g),56,FIT)
        current=snapshots[-1]
        first=snapshots[min(1,len(snapshots)-1)]
        sources=dict(live=current,static=zero,first=first,flat=net.Agent(initial[0],"flat"),
                     sharp=net.Agent(initial[0],"sharp"),vote=net.Agent(initial[0],"vote"))
        pairs={name:(src,src) for name,src in sources.items()}
        if g>=3:
            pairs.update(zero=(zero,zero),one=(first,first),probes=(zero,current),
                         reader=(current,zero),rewind=(snapshots[g-2],snapshots[g-2]))
        costs={}
        step={}
        # All forks start at the actual incoming Live weights and AdamW state.
        parent=deepcopy(states["live"])
        for name,(collector,reader) in pairs.items():
            t=perf_counter()
            training=states[name] if name in states else deepcopy(parent)
            lesson,x=net.lessons(collector,book,bank,mode,reader)
            net.update(training,lesson,x,seed(KEY,"update",g))
            labels=folder/f"labels-{mode}-{name}-{g}.npz"
            with labels.open("xb") as stream:
                np.savez(stream,target=lesson.target,count=lesson.count)
            step[name]=dict(lesson.audit,archive=sha256(labels.read_bytes()).hexdigest())
            if name=="live":
                snapshots.append(net.Agent(deepcopy(training[0])))
            if name=="live" or name in SWAPS or g==ROUNDS:
                tag=f"g{g}" if name=="live" else f"{name}{g}" if name in SWAPS else name
                models[tag]=save(mode,tag,net.Agent(training[0]),folder)
            costs[name]=perf_counter()-t
        logs.append(costs)
        history.append(step)
        print(mode,g,"labels",*[step[z]["certified"] for z in PATHS],
              round(perf_counter()-begin,3),flush=True)
    return dict(models=models,history=history,wall=logs,seconds=perf_counter()-begin)


def main():
    net.deterministic()
    if OUT.exists():
        raise FileExistsError(OUT)
    CACHE.mkdir(parents=True)
    data=dict(hashes=hashes(),key=KEY,numpy=np.__version__,torch=torch.__version__)
    for mode in MODES:
        data[mode]=fit(mode)
    with OUT.open("x") as fd:
        print(json.dumps(data,separators=(",",":"),allow_nan=False),file=fd)


if __name__=="__main__":
    main()
