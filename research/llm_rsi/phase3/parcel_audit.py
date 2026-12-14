"""53B audit. Check a whole teaching direction including both Qwen factors."""

from hashlib import sha256
import json

import torch

from . import factor_lora, order_model as om, parcel_fit as fit, parcel_trial as pt
from . import parcel_cycle as cycle, parcel_step as step, parcel_price_trial as trial
from .domain import HERE


def audit(r,g,probe,test,v,ref):
    slope,arms,_ = trial.labels(r,g,probe.g,probe.exam,v)
    target = arms["best"]
    if sha256(target.astype("float32").tobytes()).hexdigest()!=ref["best"]["target"]:
        raise ArithmeticError("different proof")
    d = target-v
    def evaluate(t):
        out = step.adam(r,g,torch.tensor(v+t*d,dtype=torch.float32))
        return probe.values(r,out)[:,0].mean().item(),out
    y,out = evaluate(0)
    adjoint = float(slope@d)
    h = .05
    observed = (4*evaluate(h/2)[0]-evaluate(h)[0]-3*y)/h
    if abs(adjoint-observed)>3e-5:
        raise ArithmeticError("wrong direction")
    z = step.logits(r,probe.g,out).detach()
    w = step.logits(r,test.g,out).detach()
    grid = (.5,.75,1.,1.025,1.05,1.25,1.5,2.,3.,4.)
    levels = [probe.exam.probability(m*z).mean().item() for m in grid]
    k = max(range(len(grid)),key=levels.__getitem__)
    base = cycle.scores(test.exam.probability(w))
    high = cycle.scores(test.exam.probability(step.logits(r,test.g,evaluate(1)[1]).detach()))
    alt = cycle.scores(test.exam.probability(grid[k]*w))
    small = cycle.scores(test.exam.probability(1.025*w))
    def paired(x):
        q = x-base
        return dict(mean=q.mean(0).tolist(),se=(q.std(0)/q.shape[0]**.5).tolist())
    return dict(adjoint=adjoint,observed=observed,grid=grid,levels=levels,selected=grid[k],
                tuned=paired(alt),high=paired(high),small=paired(small))


def main():
    torch.set_num_threads(1)
    head = factor_lora.Head(om.CACHE,contexts=om.CONTEXT)
    g,source = pt.panel(9356,18,52,1536,False)
    h,coach = pt.panel(9358,19,55,384,False)
    j,shift = pt.panel(9359,21,60,1024,True)
    ref = json.loads((HERE/"parcel-price-9359.json").read_bytes())
    if any(ref[k]["node_digest"]!=obj["node_digest"] for k,obj in
           (("source",source),("probe",coach),("test",shift))):
        raise ArithmeticError("different jobs")
    rows = []
    for i,(r,_) in enumerate(fit.train(g,9356,"live",head),1):
        if i in (1,5):
            v = fit.continuation(g,2*r.run(g))
            row = audit(r,g,cycle.Panel(h,r),cycle.Panel(j,r),v,ref["views"][i])
            print(i,row["adjoint"],row["observed"],row["selected"],row["small"]["mean"],row["tuned"]["mean"])
            rows.append(dict(visit=i,**row))
        if i==5:
            break
    record = dict(rows=rows,question_cache=head.meta["base_sha256"],
                  weights=head.meta["weights"],sources={k:sha256((HERE/k).read_bytes()).hexdigest()
                        for k in ("parcel_audit.py","parcel_cycle.py","parcel-price-9359.json")})
    with (HERE/"parcel-audit-9359.json").open("x") as f:
        print(json.dumps(record,sort_keys=True,allow_nan=False),file=f)


if __name__=="__main__":
    main()
