"""53B. Price feasible teaching signals through a full AdamW step."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from . import factor_lora, order_model as om, parcel_trial as pt
from . import parcel_fit as fit, parcel_price as price, parcel_step as step
from .domain import HERE


def measure(g, exam, r, w):
    p = exam.probability(step.logits(r,g,w))
    return torch.stack([p.mean(),(1-(1-p)**4).mean(),(1-(1-p)**16).mean()])


def prices(g, c):
    high = price.quote(g,c)
    low = price.quote(g,-c)
    maximum,free = high.buy(g.n)
    extra,best = high.buy(0)
    least,worst = low.buy(0)
    for x,score in ((free,maximum),(best,extra),(worst,-least)):
        price.verify(g,x)
        if abs(x@c-score)>1e-8:
            raise ArithmeticError("inconsistent price")
    can = high.score[np.arange(len(g.rows)),:]
    record = dict(priced=int(np.isfinite(can[g.n:]).all(1).sum()),loss=int(best[:g.n].sum()-free[:g.n].sum()),
                  floor=-least,ceiling=extra,relaxed=maximum)
    return dict(free=free,best=best,worst=worst),record


def labels(r,g,probe,exam,v):
    y = torch.tensor(v,dtype=torch.float32,requires_grad=True)
    w = step.adam(r,g,y,create_graph=True)
    z = measure(probe,exam,r,w)[0]
    c = torch.autograd.grad(z,y)[0].double().numpy()
    arms,info = prices(g,c)
    return c,arms,info


def run(g,probe,test,head):
    a,b = step.Exam(probe),step.Exam(test)
    uniform = fit.continuation(g,np.zeros(len(g.rows)))
    oracle = (g.remaining<4).astype(float)
    r = fit.Ranker(g,9356,head)
    views = []
    for i in range(6):
        start = perf_counter()
        live = fit.continuation(g,2*r.run(g))
        c,arms,info = labels(r,g,probe,a,live)
        arms.update(live=live,uniform=uniform,oracle=oracle)
        for name,target in arms.items():
            y = torch.tensor(target,dtype=torch.float32)
            out = step.adam(r,g,y)
            row = dict(price=float((target-live)@c),changed=int((abs(target-live)[g.edges]>.1).sum()),
                       solves=float(target[:g.n].sum()),target=sha256(y.numpy().tobytes()).hexdigest(),
                       probe=measure(probe,a,r,out)[0].item(),test=measure(test,b,r,out).tolist())
            info[name] = row
            if name=="live":
                predicted = out
        r.fit(g,g.edges,live,1)
        info["delta"] = max(float((x-y).detach().abs().max()) for x,y in zip(step.weights(r),predicted))
        if info["delta"]>2e-6:
            raise ArithmeticError("invalid optimizer step")
        r.fit(g,g.edges,live,7)
        info["snapshot"] = measure(test,b,r,step.weights(r)).detach().tolist()
        info["seconds"] = perf_counter()-start
        print(i,"edges",info["priced"],"foregone",info["loss"],"baseline",round(info["live"]["test"][0],5))
        for n in ("best","worst","free","uniform","oracle"):
            x = info[n]
            delta = x["price"],x["probe"]-info["live"]["probe"],x["test"][0]-info["live"]["test"][0]
            print(n,*[round(k*10000,2) for k in delta])
        views.append(info)
    return views


def main():
    torch.set_num_threads(1)
    head = factor_lora.Head(om.CACHE,contexts=om.CONTEXT)
    g,source = pt.panel(9356,18,52,1536,False)
    old = json.loads((HERE/"parcel-9357.json").read_bytes())
    if source["node_digest"]!=old["training"]["node_digest"]:
        raise ArithmeticError("practice tree changed")
    probe,practice = pt.panel(9358,19,55,384,False)
    test,audit = pt.panel(9359,21,60,1024,True)
    result = run(g,probe,test,head)
    output = dict(views=result,source=source,probe=practice,test=audit,
                  sources={k:sha256((HERE/k).read_bytes()).hexdigest() for k in
                           (*pt.SOURCES,"parcel_price.py","parcel_step.py","parcel_price_trial.py")})
    with (HERE/"parcel-price-9359.json").open("x") as f:
        print(json.dumps(output,sort_keys=True,allow_nan=False),file=f)


if __name__=="__main__":
    main()
