"""38D. Known-pair calibration sandbox and separate public self-fit experiment."""

from time import perf_counter

import numpy as np

from . import refit_trial as old, tied as t, tied_mean, tied_menu

f,a,q,r = old.f, old.a, old.q, old.r
LAW, CORRUPT, FIT, OUT = 9139,9140,9141,9142
CASES, PANELS = 256,24
NAME = q.HERE/f"tied-{FIT}.json"


def moments(v):
    c = r.task.enc.ALIASES
    idx = r.task.split()[:4].ravel()[:,None]*c+np.arange(c)
    ids = r.task.storage()[idx]
    p,n = tied_mean.centered(v,ids)
    rho = float(np.trace(p-n)/np.trace(p+n))
    return p,n,rho


def analytic(v):
    p,n,rho = moments(v)
    mean = {}
    basis = r.task.seed
    for rows in (9,16,32):
        # A principal block keeps the independent raw check small.
        inputs=(p[:16,:16], n[:16,:16], rows, 2)
        mean[str(rows)]=dict(raw=tied_mean.direct(*inputs,8192,basis(LAW,"raw",rows)),
                             theory=tied_mean.projected(*inputs,2048,basis(LAW,"project",rows)))
    sims={}
    for b in (4,5,6,8,16):
        m=32*b
        z,h=t.prediction(m,128,2,rho,8192,basis(LAW,"pair",b))
        sims[str(b)]=dict(win=float(np.mean((z>0)+.5*(z==0))),
                          risk=float(1-.5*np.exp(-np.maximum(z,0)).mean()),
                          limit=t.information(m,128,2),sample=m*float(h.mean())/(4*128),
                          menu=tied_menu.simulate(b,128,rho,4096,basis(LAW,"menu",b)))
    return dict(rho=rho,mean=mean,sims=sims)


def try_challenge(x,old,rho):
    b,n=len(x),x.shape[1]
    order=np.tile(np.arange(n),(b,1))
    results={}
    for k,alpha in (("trace",rho),("fit",None),("high",.96)):
        o,p,c,_=t.classify(x,old,order,.0001,alpha)
        results[k]=(o[0].tolist(),float(p[0]),float(c))
    return results


def challenge(v,rho):
    """The organizer supplies correct background pairs. One company may have a swap."""
    rng = np.random.default_rng(r.task.seed(CORRUPT,"question"))
    pairings=tied_menu.menu()[1][:,16::2]//2-8
    labels=rng.integers(29,size=CASES)
    out={k:[] for k in ("trace","fit","high")}
    for j,h in enumerate(labels):
        x,y,book=a.sample(v,(CORRUPT,j),8,[5,6],0.)
        true=a.actual(book)[:,:,0]
        flags=np.full(8,-1)
        flags[0]=h-1
        shown=f.swaps(true,y,flags)[1]
        records=try_challenge(x,shown,rho)
        for k,(order,p,c) in records.items():
            idx,=np.flatnonzero((pairings==order).all(1))
            out[k].append([int(idx),p,c])
    summary={}
    for k,log in out.items():
        chosen,conf,est=np.transpose(log)
        acc=float(np.mean(chosen==labels))
        summary[k]=dict(success=acc,confidence=float(conf.mean()),gap=float(conf.mean()-acc),
                        correlation=float(est.mean()))
    return dict(target=labels.tolist(),outputs=out,rates=summary)


def improve(x,y,rho):
    start=a.start(x,y)
    orders={"start":[start]}
    curve=[]
    for k,alpha,lam in (("trace",rho,.0001),("fit",None,.0001),("frozen",None,.0001),
                        ("high",.96,.0001),("regular",.96,.25)):
        steps=[start]
        for i in range(6):
            choice,_,est,_=t.classify(x,y,steps[-1],lam,alpha)
            if k=="fit":
                curve.append(est)
            if k=="frozen" and i==0:
                alpha=est
            steps.append(choice)
        orders[k]=steps[1:]
    for k,pos in (("old",0),("separate",1)):
        h=start
        steps=[]
        for _ in range(6):
            yy=f.gather(y,h)
            val=f.costs(x,yy,np.linalg.inv(f.fit(x,yy,.5)))[pos]
            h=f.swaps(h,y,np.where(val.min(1)<0,val.argmin(1),-1))[0]
            steps.append(h)
        orders[k]=steps
    return orders,curve


def ladder(v,models):
    rows={k:[] for k in models}
    for n in q.RUNGS:
        s,z=r.school(OUT,[7],n,q.VENDORS)
        scales=tuple(map(q.d.norm,r.scores(np.eye(v.shape[-1]),s,v)))
        noise=np.random.default_rng(r.task.seed("cross-tries",OUT,n)).gumbel(
            scale=.01,size=(2,q.VENDORS,q.SAMPLES,n,n))
        for k,heads in models.items():
            rows[k].append(q.outcomes(q.ladder(v,heads,s),z,scales,noise,False))
    return {k:q.summarize(z) for k,z in rows.items()}


def pilot(v,b,eps,rho):
    models,records={},[]
    for j in range(PANELS):
        x,y,book=a.sample(v,(FIT,b,j),b,[5,6],eps)
        path,est=improve(x,y,rho)
        for k,states in path.items():
            neg=f.fit(x,f.gather(y,states[-1]),.10)[1]
            models.setdefault(k,[]).append(np.linalg.inv(neg))
        true=a.actual(book)
        log={}
        for k,states in path.items():
            w=np.stack(states)
            log[k]=dict(counts=(w[...,None]==true).sum(axis=(1,2,3)).tolist(),
                        orders=w.astype("u1").tobytes().hex())
        records.append(dict(fit=est,paths=log,bits=q.pack(book[-1])))
    rates={k:(np.mean([r["paths"][k]["counts"] for r in records],axis=0)/(b*16)).tolist()
           for k in models}
    return dict(records=records,rates=rates,deploy=ladder(v,models))


def checks(model,challenge,runs):
    out={}
    for rows,v in model["mean"].items():
        x,dx=v["raw"]
        y,dy=v["theory"]
        out["mean"+rows]=bool(y>0 and abs(x-y)<4*np.hypot(dx,dy))
    sims=model["sims"]
    for b in ("5","6","8","16"):
        s=sims[b]
        p,h,e=s["menu"]
        out["pair"+b]=abs(s["risk"]-s["win"])<.02 and abs(s["limit"]-s["sample"])<.01
        out["menu"+b]=abs(p-h)<4*e
    out["slope"]=.51<sims["5"]["menu"][0]<.60 and .85<sims["8"]["menu"][0]<.91
    table=challenge["rates"]
    out["gap"]=table["trace"]["gap"]>.035
    out["improve"]=table["high"]["success"]>max(table[k]["success"] for k in ("fit","trace"))+.06
    for mode,raw in runs.items():
        for n,z in raw.items():
            rates=z["rates"]
            out[mode+"_feedback"+n]=abs(rates["fit"][-1]-rates["frozen"][-1])<.01
            out[mode+"_regular"+n]=rates["regular"][-1]>rates["fit"][-1]+.025
            out[mode+"_deploy"+n]=z["deploy"]["regular"]["hit"][0]>z["deploy"]["old"]["hit"][0]
    return out


def code():
    return {**old.code(),**{n:q.enc.digest(q.HERE/n) for n in
                            ("tied.py","tied_mean.py","tied_menu.py","tied_trial.py","TIED.md")}}


def main():
    start=perf_counter()
    v=q.lesson_rule.load().x.astype(float)
    theory=analytic(v)
    rho=theory["rho"]
    quiz=challenge(v,rho)
    print("models",round(perf_counter()-start,1))
    runs={}
    for m,eps in q.t.MODES.items():
        runs[m]={str(b):pilot(v,b,eps,rho) for b in (8,16)}
        print(m,round(perf_counter()-start,1))
    gates=checks(theory,quiz,runs)
    print(gates)
    q.write(NAME,dict(code=code(),theory=theory,challenge=quiz,runs=runs,gates=gates,
                      seconds=perf_counter()-start))


if __name__=="__main__":
    main()
