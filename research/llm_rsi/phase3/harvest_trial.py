"""37D public single pass. Train solver and verifier before opening the monitors."""

from time import perf_counter
import numpy as np
from . import harvest_teach as h

d, t, dp = h.model.d, h.t, h.dp
KEY, RESET, VENDORS = 9124, 9125, 9126
CONTROLS = ("fixed","active","max","hedge","hedge2","single","pair","triple",
            "first","all","extra")
ARMS = ("live","yield","robust","learn2",*CONTROLS)
RESET_CONTROLS = ("active","max","hedge","hedge2","single","pair","triple","all","extra")
CAL = ((.417,.480,.523,.574,.619,.656,.690),(.522,.573,.625,.681,.736,.780,.818))


def sources():
    names = ("harvest_plan.py","harvest_teach.py","harvest_trial.py","GROUPS.md")
    return {**h.model.sources(), **{f:d.enc.digest(d.HERE/f) for f in names}}


def practice():
    return [t.h.public((KEY,g),range(4),h.POOL) for g in range(t.GEN)]


def transfer():
    return [t.h.public((RESET,g),[5,6],h.POOL) for g in range(3)]


def freeze(basis, eps):
    panels = practice()
    programs, runs = {}, {}
    for arm in ARMS:
        path, writers, swaps, data = h.train(basis, panels, arm, eps)
        runs[arm] = data
        if arm == "live":
            programs.update({f"g{i}":v for i,v in enumerate(path)})
            programs.update(swaps)
            saved = writers
        else:
            programs[arm] = path[-1]
            if arm == "all":
                anchor = path[2]
    return programs, runs, saved, anchor


def reset(basis, writers, anchor, eps):
    """A frozen outsider proposes each match. Every pupil starts from zero."""
    start = perf_counter()
    panels = transfer()
    fixed = [h.propose(basis,anchor,*x[:2]) for x in panels]
    programs, traces = {}, {}
    designs = {f"g{i}":("live",w) for i,w in enumerate(writers)}
    designs.update({k:(k,None) for k in RESET_CONTROLS})
    for name,(arm,w) in designs.items():
        memory, traces[name] = [], []
        student = t.initial()
        for panel, offers in zip(panels,fixed,strict=True):
            if arm in ("all","extra"):
                lesson, trace = h.full(basis,panel,eps,h.B*(h.WIDTH if arm=="extra" else 1))
            else:
                lesson, _, trace = h.collect(basis,panel,offers,w,arm,eps)
            student = h.step(student,memory,lesson)
            memory.append(lesson)
            traces[name].append(trace)
        programs[name] = student
    return programs, dict(anchor=t.digest(anchor), traces=traces, seconds=perf_counter()-start)


def monitor(basis, programs, customers, scale):
    rows, adjusted = {}, {}
    hashes = {k:t.digest(w) for k,w in programs.items()}
    for key,w in programs.items():
        arrays = [t.rule.predict(h.design(basis, ref, x),w) for ref,x,_,_ in customers]
        rows[key] = d.evaluate(arrays, customers)
        adjusted[key] = d.evaluate(arrays, customers, scale)
    assert hashes == {k:t.digest(w) for k,w in programs.items()}
    return dict(raw=rows,adjusted=adjusted,hashes=hashes)


def forecast(basis, solvers):
    ref,x,y,_ = t.h.public((RESET,"width"),[5,6],8192)
    out = {}
    for g in range(7):
        offers = h.propose(basis,solvers[f"g{g}"],ref,x)
        order = np.argsort(-offers.top,kind="stable")
        out[g] = []
        for n in (8192,4096):
            k = int((offers.label[order[:n]]==y[order[:n]]).sum())
            out[g].append(dict(n=n,k=k,best=dp.best(n,k),
                yields=[dp.intact(n,k,m) for m in range(1,h.WIDTH+1)]))
    return out


def predictions(table):
    err = max(abs(s["k"]/s["n"]-CAL[i][int(g)])
              for g,v in table.items() for i,s in enumerate(v))
    a,b = zip(*[[r["best"] for r in table[g]] for g in sorted(table,key=int)], strict=True)
    return dict(accuracy=err<=.045, unary=a[0]==1, pairs=a[3]==2, triples=b[4]==3,
                four=b[6]==4, rising=a[6]>a[0] and b[6]>b[0])


def screen(rows, external=False):
    path = [rows[f"g{g}"] for g in range(7)]
    end = path[-1]
    active = [rows[k] for k in (RESET_CONTROLS if external else CONTROLS)]
    progress = np.diff([r["hit"][0] for r in path])
    out = dict(growth=bool(sum(progress>=.002)>=4 and min(progress)>=-.005 and
                      sum(progress[-2:])>=.005),
               rung=end["d"]>path[0]["d"],
               gains=all(end["hit"][j]>=path[0]["hit"][j]+.02 for j in range(3)),
               margin=all(end["hit"][j]>=max(r["hit"][j] for r in active)+delta
                          for j,delta in enumerate((.01,.01,0.))),
               greedy=end["map"]>=max(r["map"] for r in active),
               clean=end["invalid"]<=.05)
    if not external:
        swaps = [path[g]["hit"][0]-max(rows[f"{k}{g}"]["hit"][0] for k in
                  (("zero","one") if g==3 else ("zero","one","lag"))) for g in t.FORK]
        out["causal"] = min(swaps)>=-.005 and sum(x>=.005 for x in swaps)>=2
    return out


def experiment(basis, mode):
    start = perf_counter()
    eps = t.MODES[mode]
    programs, logs, writers, anchor = freeze(basis, eps)
    learners, practice_log = reset(basis,writers,anchor,eps)
    ready = perf_counter()
    urns = forecast(basis,programs)
    customers = list(d.mon.benchmark(VENDORS))
    scale = [d.norm(h.design(basis,r,x)[-1]) for r,x,_,_ in customers]
    panels = {k:monitor(basis,v,customers,scale) for k,v in
              (("direct",programs),("reset",learners))}
    gates = {k:{s:screen(v[s],k=="reset") for s in ("raw","adjusted")}
             for k,v in panels.items()}
    print(mode,predictions(urns),gates)
    return dict(keys=[KEY,RESET,VENDORS],mode=mode,sources=sources(),runs=logs,
                transfer=practice_log,urns=urns,forecasts=predictions(urns),gates=gates,
                **panels,seconds=dict(fit=ready-start,total=perf_counter()-start))


if __name__=="__main__":
    basis = t.rule.load()
    for mode in t.MODES:
        data = experiment(basis,mode)
        d.write(d.HERE/f"groups-{mode}-{KEY}.json",data)
