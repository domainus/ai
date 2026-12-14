"""39C. Two consecutive resets, plus fixed collectors with full retention."""

from time import perf_counter

import numpy as np

from . import circuit_send as relay, circuit_stats as stats, glossary_trial as old

t = relay.t
s,q,c,ev,gloss = t.s,t.q,t.c,old.ev,t.t
KEYS = [t.SOURCE,t.FIRST,t.SECOND,t.CAL,t.DEPLOY]
BARRIERS = ("unchanged","sparse","old","base","plain","random","word","unweighted")
MATCHED = ("g6",*BARRIERS,"early","mid","stale")
VARIANTS = ("all","soft","raw","none")


def path(mode):
    return q.HERE/f"circuit-{mode}-{t.SOURCE}.json"


def code():
    files = ("CIRCUIT.md","circuit.py","circuit_teach.py","circuit_send.py",
             "circuit_stats.py","circuit_trial.py","circuit_check.py")
    return {**old.code(),**{f:q.enc.digest(q.HERE/f) for f in files}}


def all_steps(runs):
    heads = {f"g{g}":h for g,h in enumerate(runs["live"][0])}
    heads.update({nm:run[0][-1] for nm,run in runs.items() if nm!="live"})
    return heads


def relay_step(teachers,room,y,key,prior,eps,times):
    results = {}
    for name,h in teachers.items():
        view = name if name in ("all","soft","raw") else "backed"
        method = "none" if name=="none" else "cover"
        start = perf_counter()
        results[name] = relay.send(room,y,prior,h,eps,key,view,method)
        times[name] = perf_counter()-start
    return results


def thin(runs,room,y,key,prior):
    """Privileged post hoc matching of genuine and false approvals separately."""
    labels = {nm:s.collide(y,*runs[nm][1].T) for nm in MATCHED}
    masks = {nm:np.zeros(len(v),bool) for nm,v in labels.items()}
    order = np.random.default_rng(s.task.seed("diagnostic",key)).permutation(len(masks["g6"]))
    counts = []
    for good in (True,False):
        ix = {nm:order[(runs[nm][2] & (v==good))[order]] for nm,v in labels.items()}
        k = min(map(len,ix.values()))
        counts.append(k)
        for nm in masks:
            masks[nm][ix[nm][:k]] = True
    codes = c.encode(room.z)
    heads = {nm:t.train(room,prior,codes,runs[nm][1],mask) for nm,mask in masks.items()}
    return heads,dict(count=counts,keep={nm:q.pack(v) for nm,v in masks.items()})


def fixed(room,y,prior,key,eps,name):
    n = t.WIDTH+t.VERIFY
    a = np.arange(n)
    choice = np.full(len(y),-1)
    coeff = (0.,.5,1.) if name=="sparse" else (.4,1.,.75)
    b = gloss.write(room,prior,a,choice,coeff)
    flips = np.random.default_rng(s.task.seed("reply",key)).random(n)<eps
    return np.column_stack((a,b)),s.collide(y,a,b)^flips


def union(prior,blocks):
    x,z = (np.concatenate([getattr(b[0],attr) for b in blocks]) for attr in ("x","z"))
    offset = np.cumsum([0]+[len(b[0].x) for b in blocks])
    pairs = np.vstack([p+offset[j] for j,(_,p,_) in enumerate(blocks)])
    yes = np.concatenate([b[2] for b in blocks])
    return t.train(gloss.Panel(x,z,None,None),prior,c.encode(z),pairs,yes)


def pooled(inputs,rooms,runs,eps):
    prior = inputs[2]
    heads,books = {},{}
    for nm in MATCHED:
        source = runs[0]["live" if nm=="g6" else nm]
        blocks = [(room,*(source if j==0 else runs[j][nm])[1:3])
                  for j,(room,_) in enumerate(rooms)]
        heads[nm] = union(prior,blocks)
    for nm in ("sparse","unchanged"):
        blocks = [(rooms[0][0],*runs[0][nm][1:3])]
        books[nm] = []
        for (room,y),key in zip(rooms[1:],KEYS[1:3],strict=True):
            pairs,bits = fixed(room,y,prior,key,eps,nm)
            books[nm].append(dict(pairs=pairs.tolist(),answers=q.pack(bits)))
            blocks.append((room,pairs,bits))
        heads["open_"+nm] = union(prior,blocks)
    return heads,books


def learn(inputs,eps):
    times = {stage:{} for stage in ("source","pupil","next","matched")}
    home,first,second = rooms = [gloss.panel(inputs,f,k) for f,k in
                                zip((range(4),[5],[6]),KEYS[:3],strict=True)]
    prior = inputs[2]
    r0 = {}
    for name in t.ARMS:
        start = perf_counter()
        r0[name] = t.study(*home,prior,name,eps)
        times["source"][name] = perf_counter()-start
    source = all_steps(r0)
    senders = {**source,**dict.fromkeys(VARIANTS,source["g6"])}
    r1 = relay_step(senders,*first,t.FIRST,prior,eps,times["pupil"])
    pupil = {nm:v[0] for nm,v in r1.items()}
    r2 = relay_step(pupil,*second,t.SECOND,prior,eps,times["next"])
    final = {nm:v[0] for nm,v in r2.items()}
    whole,extra = pooled(inputs,rooms,(r0,r1,r2),eps)
    # Privileged diagnostics run after freezing every ordinary learner.
    matched,one = thin(r1,*first,t.FIRST,prior)
    reduced = relay_step(matched,*second,t.SECOND,prior,eps,times["matched"])
    equal,two = thin(reduced,*second,t.SECOND,prior)
    books = dict(source=stats.source_book(*home,t.SOURCE,eps,r0),
                 pupil=stats.relay_book(*first,t.FIRST,r1),
                 next=stats.relay_book(*second,t.SECOND,r2),
                 reduced=stats.relay_book(*second,t.SECOND,reduced),
                 first_equal=one,second_equal=two,open=extra)
    heads = dict(source=source,pupil=pupil,next=final,pooled=whole,
                 pupil_equal=matched,next_equal=equal)
    return heads,books,times


def gap(rows,names):
    return (np.array(rows["g6"]["hit"])-np.max([rows[k]["hit"] for k in names],0))


def screen(scores):
    result = {}
    for stage in ("source","pupil","next"):
        rows = scores[stage]
        controls = ("g0","extra",*BARRIERS)
        margins = gap(rows,controls)
        continued = gap(rows,("early","mid","stale"))
        path = [rows[f"g{g}"] for g in range(7)]
        y = np.array([row["hit"] for row in path])
        rise = np.diff(np.maximum.accumulate(y,axis=0),axis=0)
        checks = dict(growth=bool(((rise[:,:2]>=.002).all(1)).sum()>=3 and
                                  (y[6,:2]>np.max(y[:5,:2],axis=0)).all()),
                      tail=bool(np.diff(y[:,2]).min()>=-.02),
                      margin=bool((margins>=[.02,.01,0.]).all()),
                      frontier=path[-1]["d"]>max(rows[k]["d"] for k in controls),
                      continued=bool((continued>=[.005,0.,0.]).all()),
                      calibration=all(row["max_gap"]<=.15 and row["false"]<=.12
                                      for row in path))
        result[stage] = dict(checks=checks,margin=margins.tolist(),swap=continued.tolist())
    for stage in ("pooled","pupil_equal","next_equal"):
        rows = scores[stage]
        margins = gap(rows,set(rows)-{"g6"})
        cut = [.02,.01,0.] if stage=="pooled" else [0.,0.,0.]
        result[stage] = dict(checks=dict(margin=bool((margins>=cut).all())),margin=margins.tolist())
    result["pass_all"] = all(all(row["checks"].values()) for row in result.values())
    return result


def forecast(scores,books,mode):
    ranks = books["source"]["runs"]
    def end(k):
        return ranks[k]["steps"][-1]
    def diff(stage,control):
        return scores[stage]["g6"]["hit"][0]-scores[stage][control]["hit"][0]
    pred = dict(coverage=end("live")["protected"]>end("plain")["protected"]+15,
                source=diff("source","g0")>.15,transfer=diff("pupil","g0")>.08,
                attenuation=diff("next","g0")<diff("pupil","g0"))
    if mode=="blind":
        pred["backfire"] = (books["pupil"]["runs"]["g6"]["stats"]["hits"] >=
                            books["pupil"]["runs"]["all"]["stats"]["hits"]+8)
        pred["dependence"] = any(r["bad_protected"]>0 and r["iid"]<.01
                                 for r in ranks["live"]["steps"])
    return pred


def run(inputs,mode,cases,calibration):
    start = perf_counter()
    heads,books,times = learn(inputs,s.EPS[mode])
    scores = {}
    for stage,group in heads.items():
        rows = {nm:ev.test(h.fit,inputs,cases,calibration) for nm,h in group.items()}
        if "g0" in rows:
            rows["extra"] = ev.test(group["g0"].fit,inputs,cases,calibration,extra=True)
        scores[stage] = rows
        print(mode,stage,sorted([(k,round(v["hit"][0],4)) for k,v in rows.items()]))
    gates = screen(scores)
    pred = forecast(scores,books,mode)
    print(mode,pred,gates["pass_all"])
    return dict(keys=KEYS,mode=mode,code=code(),books=books,times=times,scores=scores,
                gates=gates,forecast=pred,total_seconds=perf_counter()-start)


def main():
    if any(path(mode).exists() for mode in s.EPS):
        raise FileExistsError("existing trial")
    inputs = gloss.inputs()
    cases = ev.panel(inputs[0],t.DEPLOY,q.VENDORS,7,64)
    calibration = ev.panel(inputs[0],t.CAL,ev.N_CAL,4,1)
    for mode in s.EPS:
        q.write(path(mode),run(inputs,mode,cases,calibration))


if __name__=="__main__":
    main()
