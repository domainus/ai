"""Counterfactual ceiling for the third probe. Read existing public records only."""
import json

import numpy as np

from . import reuse as r, reuse_clients as c


def diagnostic(data):
    value = r.payoff(data,"strong")
    return dict(tasks=len(value),fixed=value[:,0].mean(),perfect=value.max(1).mean(),
                changeable=int((np.ptp(value,axis=1)>0).sum()),
                improvable=int((value.max(1)>value[:,0]).sum()))


def changes(parts):
    for mode in ("strong","blind"):
        for key,h in zip(r.KEYS,parts[mode]["history"],strict=True):
            for g,row in enumerate(h,1):
                a,b = row["Live"],row["Fork0"]
                assert a["scores"][:3]==b["scores"][:3]
                if a["w"]!=b["w"]:
                    yield mode,key,g,a["chosen"],b["chosen"],max(a["scores"])-max(b["scores"])


def static_witness(data,parts):
    """Reconstruct the post hoc teacher without consulting Live's trial decisions."""
    terms = parts["terms"]
    checks = 0
    for mode in ("strong","blind"):
        task = r.Task(r.features(data,terms),r.payoff(data,mode),terms)
        for key,history in zip(r.KEYS,parts[mode]["history"],strict=True):
            w = np.zeros((task.x.shape[1],len(r.OPTIONS)))
            for (a,b),row in zip(r.order(key),history,strict=True):
                fit = task.x[a]
                diff = fit.T@(r.labels(task.value[a])-fit@w)/len(a)
                def score(k):
                    picks = (task.x[b]@(w+r.z.GRID[k]*diff)).argmax(-1)
                    return task.value[b,picks].mean()
                p,q,h = map(score,r.FIRST)
                u,v = q-p,h-p
                extra = 4 if u>0 and (v>u or -10*u<v<-4*u) else 5
                options = [*r.FIRST,extra]
                values = [p,q,h,score(extra)]
                k = min(i for i,x in zip(options,values,strict=True) if x==max(values))
                w = w+r.z.GRID[k]*diff
                np.testing.assert_array_equal(w,row["Live"]["w"])
                checks += 1
    return checks


if __name__=="__main__":
    for out in (r.z.OUT,c.OUT):
        print(out.name,diagnostic(r.z.decode(json.loads(out.read_bytes())["data"])))
    book = json.loads(r.OUT.read_bytes())
    print(*changes(book["results"]["qwen"]),sep="\n")
    print("witness",static_witness(r.z.decode(json.loads(r.z.OUT.read_bytes())["data"]),
                                   book["results"]["qwen"]))
