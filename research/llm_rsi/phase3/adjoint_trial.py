"""41A correction. Use the same practice answers and hold final support size fixed."""

import json

from time import perf_counter

import numpy as np
import torch

from . import adjoint as m, heir

a,q = m.a,m.q
s,e = a.s,a.e
SOURCE,QUIZ,RESET,CAL,DEPLOY = KEYS = [9168,9169,9170,9171,9172]
K = 6
LEVELS = [f"g{g}" for g in range(K+1)]
CONTROLS = ["g0","static","last","half","five","extra","first"]


def path(mode,original=False):
    name = "adjoint" if original else "adjoint-fixed"
    return q.HERE/f"{name}-{mode}-{SOURCE}.json"


def window(partials,n):
    """Partial rows are ordered from the initial to the final call."""
    h = partials[-n:].sum(0)
    g = partials.sum(0)
    return h,float(h@g/(np.linalg.norm(h)*np.linalg.norm(g)))


def difference(graph,w,quiz,direction,delta=1.e-6):
    def at(v):
        model,_ = m.deploy(graph,v)
        return m.loss((m.real(model.terms),m.real(model.context)),quiz).item()
    return (at(w+delta*direction)-at(w-delta*direction))/(2*delta)


def fit(train,w,n,initial=None,audit=False):
    x = w.copy()
    momentum = np.zeros_like(x)
    history,states,checks = [],[],[]
    start = perf_counter()
    for g in range(K):
        pairs = [m.train(graph,x,quiz,teacher=initial) for graph,quiz in train]
        d = np.mean([p for _,p in pairs],0)
        grad = window(d,n)[0]
        momentum = .4*momentum+grad/np.linalg.norm(grad)
        nxt = x-.2*(1-g/9)*momentum/np.linalg.norm(momentum)
        states.append(nxt)
        history.append(dict(loss=[p for p,_ in pairs],partials=[p.tolist() for _,p in pairs],
                            cosine=[window(d,j)[1] for j in range(1,K+1)]))
        x = nxt
    seconds = perf_counter()-start
    if audit:
        # Check the first wrong-sign step in each school, or the last if none.
        for i,(graph,quiz) in enumerate(train):
            ds = [np.asarray(b["partials"][i]) for b in history]
            j = next((k for k,r in enumerate(ds) if window(r,1)[1]<0),K-1)
            v = ds[j][-1]/np.linalg.norm(ds[j][-1])
            est = float(ds[j].sum(0)@v)
            num = difference(graph,w if not j else states[j-1],quiz,v)
            checks.append(dict(school=i,visit=j+1,predicted=est,measured=num))
    final = []
    for graph,quiz in train:
        model,_ = m.deploy(graph,x)
        final.append(m.loss((m.real(model.terms),m.real(model.context)),quiz).item())
    return states,dict(history=history,checks=checks,seconds=seconds,final=final)


def evaluate(writers,reset,inputs,cases,cal,original):
    scores,books,times = {},{},{}
    for i,(menu,y) in enumerate(reset):
        j = str(i)
        scores[j],books[j],times[j] = {},{},{}
        graph = m.Graph(menu)
        ok = s.collide(y,menu.left,menu.right)
        for arm in ("first","g0","extra"):
            scores[j][arm] = original["scores"][j][arm]
        for arm,w in writers.items():
            start = perf_counter()
            if arm=="first":
                continue
            if arm=="fixed_prefix":
                z = graph.start
                for v in [writers["g0"]]*5+[w]:
                    z = graph.features(z)@m.real(v)
                h,p = graph.lesson(z)
                soft,z = a.t.Rule(h.numpy(),p.numpy()),z.numpy()
            else:
                soft,z = m.deploy(graph,w)
            hard,indices = a.c.teach(menu,z)
            times[j][arm] = perf_counter()-start
            mass = m.book(m.real(z),a.c.LESSONS).numpy()
            books[j][arm] = dict(soft=float(mass@ok/mass.sum()),hard=float(ok[indices].mean()),
                                 selection=s.checksum(indices))
            for name,model in ((arm,soft),(arm+"_hard",hard)):
                if name=="g0":
                    assert s.checksum(model.terms)==original["books"][j][name]["terms"]
                    continue
                item = e.test(model,inputs,cases,cal)
                heir.shared.glossary_check.deployment(item,j+name,model,inputs,False,cases)
                scores[j][name] = item
    return scores,books,times


def screen(scores,record):
    summary = a.combine(scores)
    def acc(k):
        return np.asarray(summary[k]["hit"])
    history = record["full"]["history"]
    counts = np.array([[window(np.array(d),i)[1]<0 for i in range(1,K+1)]
                       for h in history for d in h["partials"]]).sum(0)
    x = np.array([acc(k) for k in LEVELS])
    record_gain = x[1:] - np.maximum.accumulate(x)[:-1]
    up = (record_gain[:,0]>=.002)&(record_gain[:,1]>0)
    numerical = all(abs(r["predicted"]-r["measured"])<1.e-4 for r in record["full"]["checks"])
    gates = dict(numerical=numerical,growth=bool(up.sum()>=3 and up[-2:].any()
                                                and (np.diff(x,axis=0)>=-.01).all()),
                 margin=all((x[-1]-acc(k)>=[.02,.01,.005]).all() for k in CONTROLS),
                 width=summary["g6"]["d"]>max(summary[k]["d"] for k in CONTROLS),
                 safe=all(max(abs(b["gap"]),b["false"])<=.15 for room in scores.values()
                          for b in room["g6"]["rows"]))
    gains = [float(x[-1,0]-x[0,0]),summary["g6_hard"]["hit"][0]-summary["g0_hard"]["hit"][0]]
    pooled = (np.array([h["cosine"] for h in history])<0).sum(0)
    forecast = dict(last=bool(counts[0]>0),half=bool(counts[2]<counts[0]),
                    fit=bool(np.mean(history[-1]["loss"])<np.mean(history[0]["loss"])-.03),
                    transfer=bool(acc("g6")[0]<acc("g0")[0]+.02))
    return dict(stats=summary,wrong_sign=counts.tolist(),pooled=pooled.tolist(),
                gains=gains,forecast=forecast,gates=gates,eligible=False)


def run(inputs,source,reset,cases,cal,mode):
    start = perf_counter()
    eps = s.EPS[mode]
    obs,base = heir.observe(source,SOURCE,eps)
    menus = [menu for menu,_ in source]
    layers,x,y = heir.shared.bank(menus,obs)
    w = heir.learn([x],y)
    writers = dict(g0=w,first=layers[0])
    train,bits = [],[]
    for i,menu in enumerate(menus):
        key = s.task.seed("adjoint-practice",QUIZ,i)
        quiz,answers = m.data(inputs,2+i,key,eps)
        train.append((m.Graph(menu),quiz))
        bits.append(q.pack(answers))
    records = {}
    for arm,n in (("full",6),("last",1),("half",3),("five",5),("static",1)):
        ws,records[arm] = fit(train,w,n,w if arm=="static" else None,arm=="full")
        if arm=="full":
            writers.update(zip(LEVELS[1:],ws,strict=True))
        else:
            writers[arm] = ws[-1]
        print(mode,arm,round(records[arm]["seconds"],2),flush=True)
    writers["fixed_prefix"] = writers["static"]
    original = json.loads(path(mode,True).read_text())
    assert original["source"]==base and original["answers"]==bits
    for name in ("g0","first"):
        np.testing.assert_array_equal(writers[name],original["programs"][name])
    scores,books,times = evaluate(writers,reset,inputs,cases,cal,original)
    verdict = screen(scores,records)
    print(mode,verdict["wrong_sign"],verdict["forecast"],verdict["gates"],flush=True)
    return dict(mode=mode,keys=KEYS,parent=q.enc.digest(path(mode,True)),records=records,
                programs={k:v.tolist() for k,v in writers.items()},scores=scores,
                books=books,seconds=times,result=verdict,total_seconds=perf_counter()-start)


if __name__=="__main__":
    if not __debug__ or any(path(mode).exists() for mode in s.EPS):
        raise RuntimeError("completed run or assertions off")
    torch.set_num_threads(1)
    inputs = a.t.inputs()
    source = a.group(inputs,[0,1],SOURCE)
    reset = a.group(inputs,[5,6],RESET)
    cal = e.panel(inputs[0],CAL,e.N_CAL,4,1)
    cases = e.panel(inputs[0],DEPLOY,q.VENDORS,7,64)
    for mode in s.EPS:
        q.write(path(mode),run(inputs,source,reset,cases,cal,mode))
