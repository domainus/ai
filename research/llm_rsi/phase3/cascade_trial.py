"""40A. Test the learned verifier by teaching a new solver without a reply channel."""

from time import perf_counter

import numpy as np
from scipy.special import expit

from . import cascade_fit as fit, glossary_trial as old

c,q,s,t,e = fit.c,old.q,old.s,old.t,old.ev
SOURCE, RESET, CAL, DEPLOY = KEYS = [9159,9160,9161,9162]
BASE = ("g0","extra","once_fixed","once_random","repeat_fixed","repeat_random")
OPEN = ("random","fixed","batch_fixed","batch_random")
CUT = ("freeze1","freeze2","freeze4")
GENERATIONS = tuple(f"g{i}" for i in range(fit.STEPS+1))


def code():
    files = ("circuit.py","cascade.py","cascade_fit.py","cascade_trial.py",
             "cascade_check.py","CASCADE.md")
    return {**old.code(),**{f:q.enc.digest(q.HERE/f) for f in files}}


def path(mode):
    return q.HERE/f"cascade-{mode}-{SOURCE}.json"


def group(inputs,folds,key):
    result = []
    for i in folds:
        room,y = t.panel(inputs,[i],s.task.seed("cascade-school",key,i))
        result.append((c.menu(room,inputs[2].terms),y))
    return result


def transmit(menu,program):
    # Program argument contains only vectors of 25 scalar coefficients.
    z = c.propose(menu,program)
    model,i = c.teach(menu,z)
    return model,i,z


def lesson(m,y,model,i,z):
    # Audit only, after fitting the solver.
    hit = s.collide(y,m.left[i],m.right[i])
    ok = s.collide(y,m.left,m.right)
    prob = expit(z)
    return dict(edges=len(z),hits=int(hit.sum()),precision=float(hit.mean()),
                brier=float(((prob-ok)**2).mean()),conf=float(prob[i].mean()),
                selection=s.checksum(i),terms=s.checksum(model.terms),
                context=s.checksum(model.context))


def assess(programs,rooms,inputs,cases,calibration):
    scores,books,seconds = {},{},{}
    for school,(m,y) in enumerate(rooms):
        j = str(school)
        scores[j],books[j],seconds[j] = {},{},{}
        for arm,program in programs.items():
            start = perf_counter()
            model,i,z = transmit(m,program)
            seconds[j][arm] = perf_counter()-start
            books[j][arm] = lesson(m,y,model,i,z)
            scores[j][arm] = e.test(model,inputs,cases,calibration)
            if arm=="g0":
                scores[j]["extra"] = e.test(model,inputs,cases,calibration,True)
    return scores,books,seconds


def combine(rows):
    out = {}
    for name in rows["0"]:
        items = [room[name] for room in rows.values()]
        curve = np.mean([[r["hit"][0] for r in i["rows"]] for i in items],0)
        d = max([0]+[n for n,v in zip(q.RUNGS,curve,strict=True) if v>=.5])
        out[name] = dict(d=d,max_gap=max(i["max_gap"] for i in items),
                         **{k:np.mean([i[k] for i in items],0).tolist()
                            for k in ("hit","gap","false","greedy")})
    return out


def judge(rows,books):
    stats = combine(rows)
    def acc(k):
        return np.array(stats[k]["hit"])
    def prec(k):
        return float(np.mean([b[k]["precision"] for b in books.values()]))
    track = np.stack([acc(g) for g in GENERATIONS])
    diff = np.diff(track,axis=0)
    def lead(group):
        return (track[-1]-np.max([acc(k) for k in group],0)).tolist()
    contrasts = {name:lead(group) for name,group in
                 (("fixed_rule",BASE),("collection",OPEN),("more_layers",CUT))}
    outcomes = dict(
        growth=bool((diff[1:,:2]>0).all() and (diff[:,2]>=-.01).all()),
        fixed_rule=bool((np.array(contrasts["fixed_rule"])>=[.02,.01,.005]).all()),
        collection=bool((np.array(contrasts["collection"])>=[.02,.01,.005]).all()),
        more_layers=bool((np.array(contrasts["more_layers"])>=[.005,0.,0.]).all()),
        width=stats["g6"]["d"]>max(stats[k]["d"] for k in BASE)
              and stats["g6"]["d"]>=max(stats[k]["d"] for k in (*OPEN,*CUT)),
        safe=all(stats[k]["max_gap"]<=.15 and stats[k]["false"]<=.12 for k in GENERATIONS),
        writer=prec("g6")>=.89 and prec("g6")>max(prec(k) for k in (*BASE[:1],*BASE[2:],*OPEN)))
    forecast = dict(precise=prec("g6")>.89,first=prec("g1")>prec("g0")+.06,
                    further=prec("g6")>prec("g2")+.04,
                    rewrite=contrasts["fixed_rule"][0]>.05,
                    feedback=contrasts["collection"][0]>.01,
                    old_check=bool(acc("g6")[0]>acc("freeze4")[0]+.01))
    return dict(stats=stats,forecast=forecast,lead=contrasts,gates=outcomes,
                passed=all(outcomes.values()))


def run(mode,inputs,source,reset,cases,cal):
    start = perf_counter()
    programs,logs = fit.train(source,SOURCE,s.EPS[mode])
    trained = perf_counter()
    scores,books,seconds = assess(programs,reset,inputs,cases,cal)
    result = judge(scores,books)
    print(mode,result["forecast"],result["gates"],result["lead"])
    return dict(mode=mode,code=code(),keys=KEYS,logs=logs,books=books,scores=scores,
                learn_seconds=trained-start,writer_seconds=seconds,result=result,
                total_seconds=perf_counter()-start)


if __name__=="__main__":
    if any(path(mode).exists() for mode in s.EPS):
        raise FileExistsError("completed public run")
    inputs = t.inputs()
    source = group(inputs,[0,1],SOURCE)
    reset = group(inputs,[5,6],RESET)
    cal = e.panel(inputs[0],CAL,e.N_CAL,4,1)
    cases = e.panel(inputs[0],DEPLOY,q.VENDORS,7,64)
    for mode in s.EPS:
        q.write(path(mode),run(mode,inputs,source,reset,cases,cal))
