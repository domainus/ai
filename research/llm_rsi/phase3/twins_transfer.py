"""Public reset. Score the frozen recipes on harder, new networks, with branch controls."""
from hashlib import sha256
import json
from math import comb
from time import perf_counter

import numpy as np

from . import clinic, network, twins as t, twins_learn as c
from .domain import HERE, seed

KEY, COUNT, SITES = 8192, 64, 20
WIDTHS, STARTS, CAP = (12,16,20,24,32,48,64), 16, 64
OUTPUT = HERE/f"twin-clients-{KEY}.json"
OFFLINE = c.STEPS*2*(c.FIT+9*c.JURY)
PRACTICE = t.WAVES*t.N*t.frame.CAP
SPLIT = ("fork_static","fork_first","fork_expert","old_grade","old_source")
EXTRA = ("direct","long")
CONTROLS = ("valid","hand",*EXTRA,*c.LINEAGES[1:])


def caps(arm):
    extra = {"direct":PRACTICE,"long":OFFLINE*PRACTICE//COUNT}.get(arm,0)
    whole,left = divmod(extra//STARTS,len(WIDTHS))
    return [CAP+whole+int(i<left) for i in range(len(WIDTHS))]


def registry(history):
    book,ids = {},{}
    def register(rule):
        ref = len(book)
        return book.setdefault(c.tag(rule),ref)
    ids["valid"],ids["hand"] = register(t.ZERO),register(t.FIXED)
    for mode,rows in history.items():
        for step,r in enumerate(rows):
            for arm in (*c.LINEAGES,*SPLIT):
                ids[mode,step,arm] = register(r[arm]["program"])
    return ids,[dict(code=code,weight=list(w)) for code,w in book]


def client(key,target):
    rng = np.random.default_rng(seed("twin-client",key))
    fields,graphs,words,noises = [],[],[],[]
    n = len(target)
    for i,m in enumerate(WIDTHS):
        field = rng.standard_normal((n,SITES*m,t.D),dtype=np.float32)
        word = (field@target[:,i,:,None]).reshape(n,SITES,m).argmax(-1)
        p = .91*m**(-2/(SITES-1))
        graphs.append(network.draw(rng,word,m,p))
        fields.append(field)
        words.append(word)
        noises.append(.15*rng.standard_normal((n,STARTS,SITES,m),dtype=np.float32))
    return fields,graphs,words,noises


def attempts(data,w,budgets):
    fields,graphs,words,noises = data
    hit,exact,used = [],[],[]
    n = len(w)
    for i,(m,budget) in enumerate(zip(WIDTHS,budgets,strict=True)):
        scores = (fields[i]@w[:,i,:,None]).reshape(n,1,SITES,m)
        order = np.argsort(-(scores+noises[i]),axis=-1,kind="stable")
        path,cost = network.solve(graphs[i],order,np.zeros((n,STARTS,SITES),np.int32),budget)
        hit.append((path[:,:,0]>=0).sum(1).tolist())
        exact.append((path==words[i][:,None]).all(2).sum(1).tolist())
        used.append(int(cost.sum()))
    return dict(**clinic.summarize(WIDTHS,hit),valid=hit,preferred=exact,work=used,
                target_gap=float((np.sum(hit)-np.sum(exact))/np.size(hit)/STARTS))


def calibrate(key,rules,count=COUNT):
    matrices,practice,worlds = [],[],[]
    for i in range(count):
        name = (key,"client",i)
        j = t.law(name)
        stream = t.school(name,j,0)
        row = [t.solve(r,stream) for r in rules]
        worlds.append(j)
        matrices.append(np.stack([b for b,_,_ in row]))
        practice.append([np.sum(cost,axis=0).tolist() for _,_,cost in row])
        if (i+1)%16==0:
            print("worlds",i+1,"rules",len(rules),flush=True)
    rng = np.random.default_rng(seed("twin-transfer",key))
    x = t.direction(rng.standard_normal((count,len(WIDTHS)+c.PROBES,t.D),dtype=np.float32))
    goals = c.predict(x,np.stack(worlds))
    cut = len(WIDTHS)
    data = client(key,goals)
    def report(matrix,label):
        w = c.predict(x,matrix)
        cosine = (goals[:,cut:]*w[:,cut:]).sum(-1).mean(1)
        return dict(**attempts(data,w,caps(label)),cosine=cosine.tolist())
    return np.stack(matrices,axis=1),practice,report


def deploy(key,rules,count=COUNT):
    b,practice,report = calibrate(key,rules,count)
    results = [report(m,"standard") for m in b]
    extra = dict(direct=report(np.zeros_like(b[0]),"direct"),long=report(b[0],"long"))
    return dict(practice=practice,results=results,extra=extra)


def units(r):
    """Equal rosters and starts. Count successful subsets before any comparisons."""
    return np.array([sum(comb(STARTS,k)-comb(STARTS-h,k) for row in r["valid"] for h in row)
                     for k in (1,4,16)],dtype=np.int64)


def screen(ids,data,mode):
    def cell(g,name):
        if name in EXTRA:
            return data["extra"][name]
        idx = name if name in ("valid","hand") else (mode,g,name)
        return data["results"][ids[idx]]
    def beats(a,b):
        return (units(a)[:2]>units(b)[:2]).all()
    line = [cell(-1,"valid")]+[cell(g,"self") for g in range(c.STEPS)]
    growth,productive,changes = [],[],[]
    for i,(a,b) in enumerate(zip(line,line[1:])):
        if b is not a:
            changes.append(i+1)
        if beats(b,a):
            growth.append(i+1)
            if i>=2 and all(beats(b,cell(i,arm)) for arm in ("fork_static","fork_first")):
                productive.append(i+1)
    peers = [cell(c.STEPS-1,arm) for arm in CONTROLS]
    total = line[-1]["total"]//STARTS
    den = np.array([total*comb(STARTS,k) for k in (1,4,16)])
    delta = units(line[-1])-np.max([units(p) for p in peers],axis=0)
    gains = delta/den
    width = max(p["depth"][0] for p in peers)
    model = [g for g in productive if data["rules"][ids[mode,g-1,"self"]]["code"]!=t.BASIC]
    wins = (len(growth)>=3 and len(productive)>=2 and model and (50*delta[:2]>=den[:2]).all()
            and delta[2]>=0 and line[-1]["depth"][0]>width)
    return dict(growth=growth,productive=productive,model=model,changes=changes,gains=gains.tolist(),
                depth=line[-1]["depth"][0],competitor=width,passed=bool(wins))


def main():
    start = perf_counter()
    raw = c.LOCK.read_bytes()
    history = json.loads(raw)["history"]
    ids,rules = registry(history)
    data = deploy(KEY,rules)
    data["rules"] = rules
    checks = {mode:screen(ids,data,mode) for mode in history}
    data.update(key=KEY,counts=COUNT,lock=sha256(raw).hexdigest(),
                caps={k:caps(k) for k in ("standard",*EXTRA)},checks=checks,
                seconds=perf_counter()-start)
    print(checks)
    with OUTPUT.open("x") as dest:
        print(json.dumps(data,separators=(",",":"),allow_nan=False),file=dest)


if __name__=="__main__":
    main()
