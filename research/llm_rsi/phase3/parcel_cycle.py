"""53C. Can optimal first-order teaching beat fixed advice and direct training?"""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from . import factor_lora, order_model as om, parcel_trial as pt
from . import parcel_fit as fit, parcel_price as price, parcel_step as step
from .domain import HERE


def scores(p):
    return torch.stack([p,1-(1-p)**4,1-(1-p)**16],dim=1)


class Panel:
    def __init__(self,g,r):
        self.g = g
        self.exam = step.Exam(g)
        self.x = r.tensor(g)

    def values(self,r,weights=None,scale=2.):
        if weights is not None:
            return scores(self.exam.probability(step.logits(r,self.g,weights)))
        z = r.score(self.x,self.g.context)
        return scores(self.exam.probability(scale*z.double()))


@torch.no_grad()
def tune(r,b,exams):
    grid = (.25,.5,1.,1.5,2.,3.,4.,6.,8.)
    p = torch.stack([b.values(r,scale=m).mean(0) for m in grid])
    best = grid[p.mean(1).argmax().item()]
    rates = [t.values(r,scale=best).mean(0).tolist() for t in exams]
    return dict(multiple=best,development=p.tolist(),rates=np.mean(rates[:-1],0).tolist(),shift=rates[-1])


def reward(p, first):
    return p[:,0].mean() if first else p.mean()


def assign(r,g,h,first,base):
    y = torch.tensor(base,dtype=torch.float32,requires_grad=True)
    out = step.adam(r,g,y,create_graph=True)
    obj = reward(h.values(r,out),first)
    c = torch.autograd.grad(obj,y)[0].double().numpy()
    _,labels = price.quote(g,c).buy(0)
    price.verify(g,labels)
    if not np.array_equal(labels[:g.n],g.remaining[:g.n]<4):
        raise ArithmeticError("lost a recoverable job")
    return labels,float((labels-base)@c)


def direct(r,a,b,first):
    p = torch.cat((a.values(r),b.values(r)))
    loss = -reward(p,first)
    r.opt.zero_grad()
    loss.backward()
    r.opt.step()


def evaluate(r,exams,mask):
    with torch.no_grad():
        parts = [p.values(r).numpy() for p in exams]
    ladder = np.array([p.mean(0) for p in parts[:-1]])
    read = dict(by_load=ladder.tolist(),rates=ladder.mean(0).tolist(),
                star=np.where(ladder>=.5,np.array(pt.LEVELS)[:,:1],0).max(0).tolist(),
                shift=parts[-1].mean(0).tolist(),
                minimum=[parts[-1][mask==d].mean(0).tolist() for d in (1,2,3,4)])
    return read,np.concatenate(parts)


NAMES = ("uniform","live","once","freeze","each","price","first","direct","direct1","net","net_direct")


def train(g,head,a,b,exams,name):
    r = fit.Ranker(g,9356,None if name.startswith("net") else head)
    v = fit.continuation(g,np.zeros(len(g.rows)))
    past = v
    elapsed = 0.
    count = 0
    for visit in range(6):
        start = perf_counter()
        bill = []
        # Everyone gets the same warm start. G0's sign update has nearly zero price.
        if visit==0 or name=="uniform":
            r.fit(g,g.edges,v,8)
        elif name in ("direct","direct1","net_direct"):
            for _ in range(8):
                direct(r,a,b,name=="direct1")
        elif name=="live":
            r.fit(g,g.edges,fit.continuation(g,2*r.run(g)),8)
        else:
            for t in range(8):
                last = {"once":1,"freeze":2}.get(name,5)
                if visit<=last and (t==0 or name=="each"):
                    base = fit.continuation(g,2*r.run(g))
                    v,pred = assign(r,g,b,name=="first",base)
                    bill.append(dict(new=int((v[g.edges]!=past[g.edges]).sum()),price=pred,
                                     digest=sha256(v.tobytes()).hexdigest()))
                    past = v
                    count += 1
                r.fit(g,g.edges,v,1)
        elapsed += perf_counter()-start
        stats,p = evaluate(r,exams,exams[-1].g.remaining[:exams[-1].g.n])
        stats.update(seconds=elapsed,prices=count,bill=bill)
        if visit==5:
            then = perf_counter()
            stats["tuned"] = tune(r,b,exams)
            stats["tuning_s"] = perf_counter()-then
        yield stats,p


def run(g,h,tests,head):
    template = fit.Ranker(g,9356,head)
    since = perf_counter()
    a,b = Panel(g,template),Panel(h,template)
    exams = [Panel(t,template) for t in tests]
    seconds = perf_counter()-since
    base,init = evaluate(template,exams,tests[-1].remaining[:tests[-1].n])
    history,final,warm = {},{},{}
    for name in NAMES:
        rows,path = zip(*train(g,head,a,b,exams,name))
        history[name] = rows
        final[name] = path[-1]
        init_class = "net" if name.startswith("net") else "qwen"
        if not np.array_equal(path[0],warm.setdefault(init_class,path[0])):
            raise ArithmeticError("warm starts differ within model class")
        print(name,*(round(100*x,2) for x in rows[-1]["rates"]+rows[-1]["shift"]),round(rows[-1]["seconds"],2))
    n = len(init)-tests[-1].n
    paired = {}
    for name,p in final.items():
        delta = final["price"]-p
        paired[name] = [dict(mean=x.mean(0).tolist(),se=(x.std(0,ddof=1)/np.sqrt(len(x))).tolist())
                        for x in (delta[:n],delta[n:])]
    return dict(g0=base,history=history,paired=paired,queue_build_s=seconds)


def main():
    torch.set_num_threads(1)
    head = factor_lora.Head(om.CACHE,contexts=om.CONTEXT)
    g,source = pt.panel(9356,18,52,1536,False)
    h,coach = pt.panel(9358,19,55,384,False)
    tests,audits = zip(*(pt.panel((9357,n),n,d,192,True) for n,d in pt.LEVELS))
    shifted,audit = pt.panel(9359,21,60,1024,True)
    old = json.loads((HERE/"parcel-9357.json").read_bytes())
    recent = json.loads((HERE/"parcel-price-9359.json").read_bytes())
    for cur,ref in zip([source,coach,*audits,audit],[old["training"],recent["probe"],*old["tests"],recent["test"]],strict=True):
        if cur["node_digest"]!=ref["node_digest"]:
            raise ArithmeticError("forest mismatch")
    data = run(g,h,(*tests,shifted),head)
    if not np.allclose(data["history"]["live"][-1]["shift"],recent["views"][-1]["snapshot"],atol=1e-9,rtol=0):
        raise ArithmeticError("53B mismatch")
    output = dict(**data,source=source,coach=coach,ladder=audits,shift=audit,
                  sources={k:sha256((HERE/k).read_bytes()).hexdigest() for k in
                           (*pt.SOURCES,"parcel_price.py","parcel_step.py","parcel_cycle.py")},
                  weights=head.meta["weights"],question_cache=head.meta["base_sha256"])
    with (HERE/"parcel-cycle-9359.json").open("x") as f:
        print(json.dumps(output,sort_keys=True,allow_nan=False),file=f)


if __name__=="__main__":
    main()
