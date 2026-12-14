"""38C public test. Hidden alignments used only after every proposal on a panel."""

from time import perf_counter

import numpy as np

from . import refit as f, refit_law as law, refit_data as a
from . import carry_trial as q

r = a.r
LAW, FIT, CHECK = 9136, 9137, 9138
SIZES = (4,7,8,9,12,16,24)
BLOCKS = 24
RIDGE = 1.e-4
NAME = q.HERE/f"refit-{FIT}.json"


def direct(lam, count, key):
    rng = np.random.default_rng(key)
    d=len(lam)
    costs=[]
    for _ in range(count):
        z=rng.normal(size=(2,d,d))
        z[1] *= np.sqrt(lam)
        val=np.linalg.slogdet(z)[1].sum()
        z[:,:2]=z[::-1,:2].copy()
        costs.append(2*(np.linalg.slogdet(z)[1].sum()-val))
    costs=np.array(costs)
    def pack(v):
        return [float(v.mean()),float(v.astype(float).std(ddof=1)/np.sqrt(count))]
    return dict(actual=pack(costs),win=pack(costs>0))


def gaussian(v):
    count=r.task.enc.ALIASES
    idx=r.task.split()[:4].ravel()[:,None]*count+np.arange(count)
    lam=law.spectrum(*law.population(v,r.task.storage()[idx]))
    record={}
    for k,eig in (("isotropic",np.full(len(lam),.12)),("matched",lam)):
        record[k]=dict(reduced=law.predict(eig,16384,2,r.task.seed(LAW,k)),
                       direct=direct(eig,1024,r.task.seed(LAW,k,"full")))
    return record


def audit(x,y,order,ridge=RIDGE):
    picked=f.gather(y,order)
    base=f.fit(x,picked,ridge)
    inv=np.linalg.inv(base)
    m,c=f.costs(x,picked,inv)
    if np.any(m<c-1.e-7):
        raise ArithmeticError("tangent bound")
    table=f.pair_scores(x,picked,f.metric(inv))
    matched=(r.task.decode(table)==np.arange(x.shape[1])).all(-1)
    diag=np.diagonal(table,axis1=1,axis2=2)
    slack=diag[:,:,None]+diag[:,None,:]-2*table
    ii=np.arange(x.shape[1])
    slack[:,ii,ii]=np.inf
    # Each vendor's proposed edit holds all other orders fixed.
    def edit(z):
        flags=np.where(z.min(1)<0,z.argmin(1),-1)
        return f.swaps(order,y,flags)[0]
    flag=(m>=0)&(c<0)
    record=dict(locked=int(matched.sum()),dual=int((slack.min((1,2))>0).sum()),
                old=int((m<0).sum()),new=int((c<0).sum()),miss=int(flag.sum()),
                gain=float(c.mean()),min_slack=float((m-c).min()))
    return dict(start=order,fixed=edit(m),refit=edit(c)),record


def learners(x,y,orders):
    # A common readout. No privileged roles used in any student.
    ridge=.01*16*len(x)/x.shape[-1]
    return {k:f.metric(np.linalg.inv(f.fit(x,f.gather(y,o),ridge))) for k,o in orders.items()}


def grade(x,y,orders,record,book,eps,rep):
    true=a.actual(book)
    row={}
    for key,order in orders.items():
        row[key]=dict(correct=int((order[:,:,None]==true).sum()),order=order.astype('u1').tobytes().hex())
    out=dict(actions=row, old=record, replies=q.pack(book[-1]),
             correct_scope_rows=int((book[2]==book[3]).sum()))
    if eps==0:
        out["truth"]=audit(x,y,true[:,:,0])[1]
        uniform=np.random.default_rng(r.task.seed("random-control",FIT,len(x),rep))
        guesses=uniform.permuted(np.broadcast_to(np.arange(8),true.shape[:2]),axis=1)
        out["random"]=audit(x,y,guesses)[1]
    return out


def run(v,eps):
    rows,held={},{}
    for n in SIZES:
        fits=[]; grades=[]
        for rep in range(BLOCKS):
            x,y,book=a.sample(v,(FIT,n,rep),n,[5,6],eps)
            orders,rec=audit(x,y,a.start(x,y))
            regular,_=audit(x,y,orders["start"],.5)
            orders["stable"]=regular["refit"]
            if n in (8,16):
                fits.append(learners(x,y,orders))
            grades.append(grade(x,y,orders,rec,book,eps,rep))
        rows[str(n)]=grades
        if fits:
            held[str(n)]={k:[w[k] for w in fits] for k in fits[0]}
    return rows,held


def deploy(v,held):
    result={}
    for n,arms in held.items():
        stats={k:[] for k in arms}
        for rung in q.RUNGS:
            s,y=r.school(CHECK,[7],rung,q.VENDORS)
            scales=tuple(map(q.d.norm,r.scores(np.eye(v.shape[1]),s,v)))
            rng=np.random.default_rng(r.task.seed("cross-tries",CHECK,rung))
            noise=rng.gumbel(scale=.01,size=(2,q.VENDORS,q.SAMPLES,rung,rung))
            for k,w in arms.items():
                stats[k].append(q.outcomes(q.ladder(v,w,s),y,scales,noise,False))
        result[n]={k:q.summarize(z) for k,z in stats.items()}
    return result


def pool(row):
    table={}
    for key,logs in row.items():
        n=int(key)*len(logs)
        out={}
        for method in logs[0]["actions"]:
            out[method]=sum(v["actions"][method]["correct"] for v in logs)/(16*n)
        for family in ("old","random","truth"):
            if family in logs[0]:
                raw=[z[family] for z in logs]
                vals={k:sum(z[k] for z in raw)/n for k in ("dual","locked")}
                for tag in ("old","new","miss"):
                    vals[tag]=sum(z[tag] for z in raw)/(28*n)
                vals["gain"]=float(np.mean([z["gain"] for z in raw]))
                out[family]=vals
        table[key]=out
    return table


def screen(gauss, modes):
    gates={}
    for name,model in gauss.items():
        reduced=model["reduced"]
        w=reduced["win"][0]
        gates[name]=abs(w-.5)<.02 if name=="isotropic" else .58<w<.65
        for tag in ("win","actual"):
            x,dx=model["direct"][tag]
            y,dy=reduced["expected" if tag=="actual" else tag]
            gates[name+"_"+tag]=bool(abs(x-y)<4*np.hypot(dx,dy))
    strong=modes["strong"]["rates"]
    gates.update(arbitrary=strong["4"]["random"]["locked"]>.99 and strong["7"]["random"]["locked"]>.99,
                 beyond=.63 < 1-strong["8"]["truth"]["new"] < .95,
                 resolve=strong["16"]["truth"]["new"]<.015)
    for mode,z in modes.items():
        groups=z["rates"]
        effect=lambda k:groups[k]["refit"]-groups[k]["start"]
        gates[mode+"_trap"]=all(groups[k]["old"]["locked"]>.97 for k in ("7","8","16"))
        gates[mode+"_backfire"]=effect("8")<-.06
        gates[mode+"_stable"]=groups["8"]["stable"]-groups["8"]["refit"]>.05
        gates[mode+"_escape"]=effect("16")>.035
        gates[mode+"_transfer"]=z["deploy"]["16"]["refit"]["hit"][0]>z["deploy"]["16"]["fixed"]["hit"][0]
    return gates


def code():
    files=("refit.py","refit_data.py","refit_law.py","refit_trial.py","REFIT.md")
    return {**q.code(),**{key:q.enc.digest(q.HERE/key) for key in files}}


def main():
    start=perf_counter()
    v=q.lesson_rule.load().x.astype(float)
    model=gaussian(v)
    modes={}
    for mode,eps in q.t.MODES.items():
        row,held=run(v,eps)
        modes[mode]=dict(records=row,rates=pool(row),deploy=deploy(v,held))
        print(mode,round(perf_counter()-start,2))
    gates=screen(model,modes)
    print(gates)
    q.write(NAME,dict(code=code(),model=model,modes=modes,gates=gates,seconds=perf_counter()-start))


if __name__=="__main__":
    main()
