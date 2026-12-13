"""Run each algorithm from scratch in independent worlds. No fit feedback."""
from hashlib import sha256
import json
from math import comb
from time import perf_counter

import numpy as np
import torch as T

from . import assembler, split_controls as ctrl, split_fit as f
from . import split_graph as s, split_judge as v, twins as t
from . import twins_learn as c, twins_transfer as u
from .domain import HERE, seed

KEY,COUNT = 8312,64
OUT = HERE/f"split-reset-{KEY}.json"
LONG = (256,1024,4096,16384,65536)


def recipes(main,controls):
    unique,ids = {},{}
    def store(label,theta):
        key = theta.contiguous().numpy().tobytes()
        if key not in unique:
            unique[key] = (len(unique),theta)
        ids[label] = unique[key][0]
    store("G0",s.initial())
    for name,row in (("tuned",assembler.ORACLE),("warm",None)):
        x = s.initial()
        if row is None:
            x[:,:4] = T.tensor([.4,.65,1.,1.5,2.,2.5]).log()[:,None]
        else:
            x[:,:8] = T.tensor(row.transpose(0,2,1).reshape(6,8)).log().float()
        store(name,x)
    for mode,records in main["history"].items():
        for g,row in enumerate(records,1):
            for name,item in row.items():
                store(f"{mode}.{name}.{g}",T.tensor(item["theta"],dtype=T.float32))
    for name,records in controls["history"].items():
        store(name,T.tensor(records[-1]["theta"],dtype=T.float32))
    return ids,[theta for _,theta in unique.values()]


def brier(problem,solution,book,ids,rules):
    out = {}
    for mode in f.MODES:
        history = book["history"][mode]
        g1 = history[0]["self"]["code"]
        for g,row in enumerate(history):
            source = "G0" if g==0 else f"{mode}.self.{g}"
            b = s.program(problem,rules[ids[source]])
            codes = (row["self"]["selected"],v.DEFAULT,g1)
            vals = []
            for code in codes:
                q = v.posterior(problem,b,code)
                hit = q.gather(-1,solution.unsqueeze(-1)).squeeze(-1)
                r = q.square().sum(-1)
                score = (2*hit*(hit.sum(-1,keepdim=True)-hit)-r*(r.sum(-1,keepdim=True)-r))
                vals.append(score.mean((-1,-2))/(s.K-1))
            out[f"{mode}.{g+1}"] = T.stack(vals,-1)
    return out


def deploy(ids,rules,book):
    worlds,all_matrices,tables = [],[],[]
    times = np.zeros(len(rules))
    for offset in range(0,COUNT,4):
        keys = [(KEY,"reset",i) for i in range(offset,offset+4)]
        js = [t.law(k) for k in keys]
        rows,truths = zip(*(s.episode(k,j) for k,j in zip(keys,js,strict=True)))
        data,_ = s.present(rows,t.P)
        mats = []
        for i,theta in enumerate(rules):
            start = perf_counter()
            mats.append(s.program(data,theta).numpy())
            times[i] += perf_counter()-start
        all_matrices.append(np.stack(mats))
        worlds.extend(js)
        problem,_ = s.present(rows,v.P)
        tables.append(brier(problem,T.from_numpy(np.stack(truths)),book,ids,rules))
        print("reset",offset+4,len(rules),flush=True)
    log = {key:T.cat([p[key] for p in tables]).tolist() for key in tables[0]}
    return np.concatenate(all_matrices,axis=1),np.stack(worlds),times.tolist(),log


def clients(matrices,truth):
    rng = np.random.default_rng(seed("split-clients",KEY))
    columns = len(u.WIDTHS)
    x = t.direction(rng.standard_normal((COUNT,columns+c.PROBES,t.D),dtype=np.float32))
    goal = c.predict(x,truth)
    data = u.client(KEY,goal)

    def run(b,cap):
        t0 = perf_counter()
        w = c.predict(x,b)
        hits = u.attempts(data,w,[cap]*columns)
        cos = (goal[:,columns:]*w[:,columns:]).sum(-1).mean(1)
        return dict(**hits,cosine=cos.tolist(),seconds=perf_counter()-t0,cap=cap)

    result = [run(m,u.CAP) for m in matrices]
    for cap in LONG:
        result.append(run(matrices[0],cap))
        print("cap",cap,result[-1]["seconds"],flush=True)
    return result


def budget(book,mode):
    return (sum(book["costs"])+sum(row["self"]["seconds"] for row in book["history"][mode])
            +sum(r["seconds"] for r in book["trace"]))


def screen(output,mode):
    ids,values = output["ids"],output["rows"]
    def get(k):
        return values[ids[k]]
    def win(a,b):
        return bool(np.all(u.units(a)[:2]>u.units(b)[:2]))
    growth,productive,code,source = [],[],[],[]
    last = get("G0")
    for g in range(1,v.STEPS+1):
        r = get(f"{mode}.self.{g}")
        if win(r,last):
            growth.append(g)
            if g>=3 and all(win(r,get(f"{mode}.fork{j}.{g}")) for j in (0,1)):
                productive.append(g)
                if win(r,get(f"{mode}.fork_code.{g}")):
                    code.append(g)
                if win(r,get(f"{mode}.fork_source.{g}")):
                    source.append(g)
        last = r
    rivals = ["G0","tuned","warm",f"grid_{mode}"]+[f"{mode}.{k}.6" for k in f.ARMS[1:]]
    if mode=="blind":
        rivals.append("degree")
    eligible = [f"long.{n}" for n in LONG if get(f"long.{n}")["seconds"]<=output["budget"][mode]]
    if eligible:
        rivals.append(eligible[-1])
    best = np.max([u.units(get(name)) for name in rivals],0)
    margin = u.units(last)-best
    denominator = COUNT*len(u.WIDTHS)*np.array([comb(u.STARTS,k) for k in (1,4,16)])
    depth = max(get(name)["depth"][0] for name in rivals)
    passed = (len(growth)>=3 and len(productive)>=2 and np.all(50*margin[:2]>=denominator[:2])
              and margin[2]>=0 and last["depth"][0]>depth)
    return dict(growth=growth,productive=productive,code=code,source=source,rivals=rivals,
                margin=(margin/denominator).tolist(),depth=last["depth"][0],best_depth=depth,
                passed=bool(passed))


def main():
    start = perf_counter()
    main,extra = f.OUT.read_bytes(),ctrl.OUT.read_bytes()
    book,controls = json.loads(main),json.loads(extra)
    digest = sha256(main).hexdigest()
    if controls["lock"]!=digest or book["key"]!=f.KEY:
        raise ValueError("fit mismatch")
    ids,rules = recipes(book,controls)
    matrices,worlds,times,log = deploy(ids,rules,book)
    for j,cap in enumerate(LONG,len(rules)):
        ids[f"long.{cap}"] = j
    out = dict(key=KEY,fit=digest,controls=sha256(extra).hexdigest(),times=times,ids=ids,
               brier=log,rows=clients(matrices,worlds),budget={m:budget(book,m) for m in f.MODES})
    out["gates"] = {m:screen(out,m) for m in f.MODES}
    out["seconds"] = perf_counter()-start
    print(out["gates"])
    with OUT.open("x") as dest:
        print(json.dumps(out,separators=(",",":"),allow_nan=False),file=dest)


if __name__=="__main__":
    main()
