"""39B. Public two-generation transfer of the SQL question writer."""

from time import perf_counter

import numpy as np

from . import glossary as t, glossary_eval as ev, sieve_trial

s,q = t.s,t.q
STATIC = ("fixed","near","sparse","schedule")
BARRIERS = (*t.FIXED,"word","stale","late")


def path(mode):
    return q.HERE/f"glossary-{mode}-{t.SOURCE}.json"


def code():
    files = ("GLOSSARY.md","glossary.py","glossary_eval.py",
             "glossary_trial.py","glossary_check.py")
    return {**sieve_trial.code(),**{f:q.enc.digest(q.HERE/f) for f in files}}


def learn(inputs,eps):
    room,y = t.panel(inputs,range(4),t.SOURCE)
    results,books = {"g0":inputs[2]},{}
    for arm in t.ARMS:
        history,books[arm] = t.ask(room,y,inputs[2],eps,t.SOURCE,arm)
        if arm=="live":
            results.update({f"g{i}":entry for i,entry in enumerate(history)})
        else:
            results[arm] = history[-1]
    return results,books


def transfer(inputs,eps,heads):
    room,y = t.panel(inputs,[5,6],t.RESET)
    children,books = {},{}
    for key,rule in heads.items():
        history,books[key] = t.ask(room,y,inputs[2],eps,t.RESET,"pupil",parent=rule.terms)
        children[key] = history[-1]
    return children,books


def retained(inputs, eps, books, exams):
    """Keep all 1,152 questions. Compare the teacher to open-loop acquisition."""
    home,_ = t.panel(inputs,range(4),t.SOURCE)
    fresh,y = t.panel(inputs,[5,6],t.RESET)
    x = np.concatenate([home.x,fresh.x])
    z = np.concatenate([home.z,fresh.z])
    origin = inputs[2]

    def extract(book,offset):
        n = len(book["questions"])
        bits = np.unpackbits(np.frombuffer(bytes.fromhex(book["answers"]),np.uint8),
                             bitorder="little")[:n]
        left = np.flatnonzero(bits)
        return left+offset,np.asarray(book["questions"])[left]+offset

    def combine(a,b):
        left,right = (np.r_[l,r] for l,r in zip(extract(a,0),extract(b,len(home.x)),strict=True))
        return t.Rule(t.glossary(origin.terms,z[left]-z[right]),s.train(x,left,right))

    rules = {name:combine(books[name],exams["g6" if name=="live" else name]) for name in t.ARMS}
    rules["open_g0"] = combine(books["fixed"],exams["g0"])
    static = {}
    a = np.arange(t.PUPIL)
    flips = np.random.default_rng(s.task.seed("gloss-coin",t.RESET)).random(len(a))<eps
    for name in STATIC:
        # All source and recipient questions can be issued before seeing a single bit.
        teacher,coeff = t.picker(name,[origin],t.STEPS)
        b = t.write(fresh,teacher,a,np.full(len(y),-1),coeff)
        yes = s.collide(y,a,b)^flips
        static[name] = dict(questions=b.tolist(),answers=q.pack(yes))
        rules["open_"+name] = combine(books[name],static[name])
    hashes = {name:[s.checksum(rule.terms),s.checksum(rule.context)] for name,rule in rules.items()}
    return rules,dict(open=static,hashes=hashes)


def pooled_gate(rows):
    controls = [rows[name] for name in rows if name!="live"]
    margin = np.array(rows["live"]["hit"])-np.max([row["hit"] for row in controls],0)
    return dict(margin=margin.tolist(),win=bool(np.all(margin>=[.02,.01,0.])))


def gate(rows):
    path = [rows[f"g{g}"] for g in range(7)]
    trajectory = np.array([item["hit"] for item in path])
    last = trajectory[-1]
    controls = ("g0",*BARRIERS,"extra")
    fixed = np.max([rows[k]["hit"] for k in controls],axis=0)
    frozen = np.max([rows[k]["hit"] for k in ("second","fourth")],axis=0)
    rises = np.diff(trajectory,axis=0)
    record = np.diff(np.maximum.accumulate(trajectory,axis=0),axis=0)
    checks = dict(growth=bool(np.sum((record[:,:2]>=.002).all(1))>=3
                              and np.all(trajectory[6,:2]>trajectory[4,:2])),
                  broad=bool(np.all(last>=trajectory[0]) and rises[:,2].min()>=-.02),
                  margin=bool(np.all(last-fixed>=[.02,.01,0.])),
                  frontier=path[-1]["d"]>max(rows[k]["d"] for k in controls),
                  continued=bool(np.all(last-frozen>=[.005,0.,0.])),
                  calibration=all(item["max_gap"]<=.15 and item["false"]<=.12 for item in path))
    return dict(checks=checks,margin=(last-fixed).tolist(),continued=(last-frozen).tolist(),
                pass_all=all(checks.values()))


def run(mode,inputs,dev,calibration):
    eps = s.EPS[mode]
    start = perf_counter()
    source,first = learn(inputs,eps)
    child,second = transfer(inputs,eps,source)
    pooled,more = retained(inputs,eps,first,second)
    elapsed = perf_counter()-start
    result = dict(mode=mode,keys=[t.SOURCE,t.RESET,t.CALIBRATE,t.DEPLOY],code=code(),
                  first=first,second=second,more=more,train_seconds=elapsed)
    for stage,heads in (("direct",source),("reset",child)):
        rows = {name:ev.test(rule,inputs,dev,calibration) for name,rule in heads.items()}
        rows["extra"] = ev.test(heads["g0"],inputs,dev,calibration,extra=True)
        result[stage] = dict(scores=rows,gate=gate(rows))
        print(mode,stage,result[stage]["gate"],flush=True)
        for name,item in rows.items():
            print(name,np.round(item["hit"],4),item["d"],round(item["max_gap"],3))
    rows = {name:ev.test(rule,inputs,dev,calibration) for name,rule in pooled.items()}
    result["pooled"] = dict(scores=rows,gate=pooled_gate(rows))
    print(mode,"pooled",result["pooled"]["gate"],flush=True)
    result["predictions"] = forecast(result)
    result["seconds"] = perf_counter()-start
    return result


def forecast(rec):
    direct,reset = (rec[k]["scores"] for k in ("direct","reset"))
    n = rec["first"]["live"]["hits"]
    def acc(rows,key):
        return rows[key]["hit"][0]
    return dict(direct=acc(direct,"g6")-acc(direct,"g0")>.10,
                reset=acc(reset,"g6")-acc(reset,"g0")>.10,
                acquisition=sum(n[-2:])>sum(n[:2]),
                passive=max(acc(reset,k) for k in ("context","context2"))>=acc(reset,"g6")-.05)


def main():
    if any(path(mode).exists() for mode in s.EPS):
        raise FileExistsError("existing public run")
    inputs = t.inputs()
    calibration = ev.panel(inputs[0],t.CALIBRATE,ev.N_CAL,4,1)
    dev = ev.panel(inputs[0],t.DEPLOY,q.VENDORS,7,4*q.SAMPLES)
    for mode in s.EPS:
        q.write(path(mode),run(mode,inputs,dev,calibration))


if __name__=="__main__":
    main()
