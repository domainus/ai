"""Exact reachable terminal choices for the fixed six-stage public experiment."""
import json

import numpy as np

from . import reuse as r, reuse_clients as c


def branch(task,key):
    # Preserve one prefix per distinct exact stored coefficient array.
    z = np.zeros((task.x.shape[1],len(r.OPTIONS)))
    rows = {z.tobytes():(z,(),1)}
    sizes = []
    for g,(fit,dev) in enumerate(r.order(key),1):
        new = {}
        for w,history,mass in rows.values():
            for k in r.OPTIONS:
                d = r.advance(task,fit,dev,w,int(k))
                value = np.array(d["w"])
                name = value.tobytes()
                first = new.get(name,(None,history+(int(k),),0))
                new[name] = (value,first[1],first[2]+mass)
        rows = new
        sizes.append(len(rows))
        assert sum(n for _,_,n in rows.values())==len(r.OPTIONS)**g
        yield sizes.copy(),list(rows.values())


def outcomes(fit,monitor,terms,mode,key):
    task = r.Task(r.features(fit,terms),r.payoff(fit,mode),terms)
    x = r.features(monitor,terms)
    scouts = monitor["scout"].mean(1)
    for sizes,rows in branch(task,key):
        end = []
        for w,prefix,n in rows:
            chosen = r.observe(scouts,r.propose(x,w))
            a = c.evaluate(monitor,chosen)
            end.append((a["strong"],*a["pooled"],a["depth"][0],prefix,n))
        yield sizes,end


def perfect(data):
    # Optimistic bounds for unconstrained per-world third choices.
    scouts = data["scout"].mean(1)
    a = np.stack([r.best(scouts,(*r.FIRST,k)) for k in r.OPTIONS],1)
    row = np.arange(len(a))
    hit = data["valid"][row[:,None],a]
    for u in (r.payoff(data,"strong"),hit.sum(-1)):
        v = c.evaluate(data,a[row,u.argmax(1)])
        print("world",v["strong"],v["pooled"],v["depth"])


def main():
    fit = r.z.decode(json.loads(r.z.OUT.read_bytes())["data"])
    author = json.loads(r.OUT.read_bytes())["results"]["qwen"]
    monitor = r.z.decode(json.loads(c.OUT.read_bytes())["data"])
    perfect(monitor)
    for mode in ("strong","blind"):
        peaks = []
        for key in r.KEYS:
            sizes,end = list(outcomes(fit,monitor,author["terms"],mode,key))[-1]
            best = np.max([e[:5] for e in end],axis=0)
            peaks.append(best)
            print(mode,key,sizes,best,"pass@1 prefix",max(end,key=lambda a:a[1])[5])
        print("upper",mode,np.mean(peaks,axis=0))


if __name__=="__main__":
    main()
