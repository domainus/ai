"""38E. Six public updates of a verifier that writes its own next examples."""

from time import perf_counter

import numpy as np

from . import carry_trial as q, crossfit_law as law, crossfit_teach as t

c = t.c
LOCK = 9143
OUT = q.HERE/f"crossfit-{t.TRAIN}.json"
FIXED = ("g0","hard","warm","cold")
LEARNED = t.ARMS[1:]


def code():
    names = ("CROSSFIT.md","crossfit.py","crossfit_law.py","crossfit_teach.py",
             "crossfit_trial.py","crossfit_check.py")
    return {**q.code(), **{name:q.enc.digest(q.HERE/name) for name in names}}


def prepare(v):
    reset = [t.panel(v,(t.RESET,j),[5,6]) for j in range(t.RESETS)]
    if q.VENDORS%len(reset):
        raise ValueError("unbalanced deployment")
    return reset


def pupils(reset,rule):
    heads, trajectories = [], []
    for x,z,truth in reset:
        path = []
        def observe(_,s,f,w):
            path.append(float((c.task.decode(s).reshape(truth.shape)==truth).mean()))
        heads.append(c.rollout(x,z,rule,observe,t.STEPS))
        trajectories.append(path)
    return np.stack(heads),trajectories


def deploy(v,heads):
    reports = {name:[] for name in (*heads,"extra")}
    for n in q.RUNGS:
        data,truth = q.r.school(t.DEPLOY,[7],n,q.VENDORS)
        base = q.r.scores(np.eye(v.shape[1]),data,v)
        scales = tuple(map(q.d.norm,base))
        rng = np.random.default_rng(c.task.seed("cross-tries",t.DEPLOY,n))
        noise = rng.gumbel(scale=.01,size=(2,q.VENDORS,q.SAMPLES*4,n,n))
        for name in reports:
            extra = name=="extra"
            pair = q.ladder(v,heads["g0" if extra else name],data)
            reports[name].append(q.outcomes(pair,truth,scales,noise,extra))
    return {name:q.summarize(rows) for name,rows in reports.items()}


def screen(rows):
    path = [rows[f"g{i}"] for i in range(t.VISITS+1)]
    scores = np.array([v["hit"] for v in path])
    controls = [*FIXED,*LEARNED]
    margin = scores[-1]-np.max([rows[k]["hit"] for k in controls],axis=0)
    swaps = {}
    for i in t.SWAP:
        ids = ["zero","first"]+([] if i==3 else ["lag"])
        swaps[str(i)] = (scores[i]-np.max([rows[tag+str(i)]["hit"] for tag in ids],axis=0)).tolist()
    return dict(margin=margin.tolist(), swaps=swaps,
                win=bool(np.all(margin >= [.02,.01,0.])),
                growth=bool(np.all(np.diff(scores[:,:2],axis=0)>0)),
                frontier=path[-1]["d"]>max(rows[k]["d"] for k in controls),
                causal=all(m[0]>.005 and min(m[1:])>=0 for m in swaps.values()),
                bypass=bool(np.all(scores[-1]>rows["direct"]["hit"])),
                extra=bool(np.all(scores[-1]>rows["extra"]["hit"])),
                safe=all(abs(v["gap"])<=.15 and v["false"]<=.025 for v in path))


def run(v,reset,eps,baselines):
    start = perf_counter()
    policies, log = t.fit(v,eps)
    middle = perf_counter()
    results = {**baselines,**{k:pupils(reset,rule) for k,rule in policies.items() if k!="g0"}}
    heads = {k:h for k,(h,path) in results.items()}
    heads["direct"] = t.direct(v,log["passive"]["tapes"])[None]
    ready = perf_counter()
    rows = deploy(v,heads)
    return dict(log=log, rules={k:w.tolist() for k,w in policies.items() if k!="g0"},
                digests={k:t.digest(h) for k,h in heads.items()}, deploy=rows,
                paths={k:path for k,(_,path) in results.items()}, gate=screen(rows),
                seconds=[middle-start,ready-middle,perf_counter()-ready])


def checks(d,runs):
    a,b,u,w = (d[k] for k in ("self_fit","peer","hard","soft"))
    out = dict(lock=d["stay"]>=.995, same=abs(a[-1]-a[0])<.02,
               other=.735<b[-1]<.875, hard=u[-1]>a[-1]+.20, soft=b[-1]>w[-1]+.18)
    for mode,result in runs.items():
        rows = result["deploy"]
        rate = lambda k:rows[k]["hit"][0]
        out[mode+"_early"] = rate("g1")>rate("g0")+.01
        out[mode+"_feedback"] = abs(rate("g6")-rate("passive"))<.035
        out[mode+"_transfer"] = rate("g6")>rate("g0")+.015
    return out


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    v = q.lesson_rule.load().x.astype(float)
    d = law.study(v,LOCK)
    print("transfer",d["peer"],"same",d["self_fit"])
    reset = prepare(v)
    base = {k:pupils(reset,None if k=="g0" else k) for k in FIXED}
    runs = {}
    for mode,eps in q.t.MODES.items():
        runs[mode] = run(v,reset,eps,base)
        print(mode,runs[mode]["gate"],round(perf_counter()-start,1))
    test = checks(d,runs)
    print(test)
    q.write(OUT,dict(code=code(),lock=d,runs=runs,checks=test,seconds=perf_counter()-start))


if __name__=="__main__":
    main()
