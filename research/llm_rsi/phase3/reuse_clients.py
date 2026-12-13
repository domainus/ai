"""Public transfer to unrelated trajectories and newly drawn puzzles."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch as T

from . import reuse as r, scale as z, tutor as u, twins_transfer as c
from .domain import HERE,seed

KEY = 8405
OUT = HERE/f"reuse-{KEY}.json"
ARMS = ("Live","Independent","Sep0","Matrix")


def generate(key):
    initial = u.f.Edit(u.s.initial())
    students = dict.fromkeys(ARMS,initial)
    for g in range(1,7):
        drills = []
        for i in range(u.v.FIT):
            stamp = key,"fit",g,i
            batch = u.v.school(stamp,u.t.P)
            drills.append((batch,u.make_tests(stamp,batch.ideal)))
        for arm,old in students.items():
            expert = initial if arm=="Sep0" else old
            updated,result = u.revise(old,expert.theta,arm,drills)
            students[arm] = updated
            yield (g,arm),old.theta,updated.theta-old.theta,result


def curves(key,start,delta):
    trial = z.v.school(key,z.t.P)
    panel = z.line(key,trial.lesson,trial.ideal,start,delta)
    rng = np.random.default_rng(seed("reuse-clients",key))
    x = z.t.direction(rng.standard_normal((len(trial.ideal),len(c.WIDTHS),z.t.D),
                                         dtype=np.float32))
    targets = c.client(key,c.c.predict(x,trial.ideal.numpy()))
    grades = []
    for a in z.GRID:
        mat = z.s.program(trial.lesson,start+float(a)*delta)
        angle = (mat*trial.ideal).sum((-1,-2))/z.t.D
        scores = c.attempts(targets,c.c.predict(x,mat.numpy()),[c.CAP]*len(c.WIDTHS))
        grades.append((angle,scores))
    np.testing.assert_array_equal(T.stack([row[0] for row in grades]).T.numpy(),
                                  panel["strong"])
    for name in ("valid","preferred"):
        panel[name] = np.stack([np.asarray(row[1][name]).T for row in grades],1)
    return panel


def bank(key):
    blocks,archive = [],[]
    for (g,arm),origin,d,meta in generate(key):
        archive.append([g,arm,meta])
        for i in range(z.WORLDS//z.v.WORLDS):
            blocks.append(curves((key,"deploy",g,arm,i),origin,d))
        if arm==ARMS[-1]:
            print("age",g,flush=True)
    return archive,z.encode({k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]})


def assignments(fit,data):
    choices = {}
    means = data["scout"].mean(1)
    for name,triple in [("G0",(3,5,7)),("Narrow",(3,4,7)),("Wide",(3,6,7)),
                        ("High",(4,6,7))]:
        choices[name] = r.best(means,(0,*triple))
    for j in range(len(z.GRID)):
        choices["fixed"+str(j)] = np.full(len(means),j)
    age = np.repeat([7,6,4,4,4,3],len(ARMS)*z.WORLDS)
    choices["age"] = age
    for label,part in fit["results"].items():
        x = r.features(data,part["terms"])
        def run(w):
            return r.observe(means,r.propose(x,np.asarray(w)))
        for mode in ("strong","blind"):
            name = label+"."+mode
            choices[name+".ridge"] = run(part[mode]["ridge"])
            for j,history in enumerate(part[mode]["history"]):
                for g,row in enumerate(history,1):
                    for arm,d in row.items():
                        choices[f"{name}.{j}.{arm}.{g}"] = run(d["w"])
    return choices


def evaluate(data,actions):
    idx = np.arange(len(actions)),actions
    hits = data["valid"][idx]
    preferred = data["preferred"][idx]
    result = c.clinic.summarize(c.WIDTHS,hits.T)
    return dict(strong=float(data["strong"][idx].mean()),
                cosine=float(data["cos"][idx].mean()),
                alternatives=int((hits-preferred).sum()),**result)


def screen(mode,lookup):
    stem = "qwen."+mode+"."
    def value(name):
        return lookup[name]["strong"]
    def score(arm,g):
        return np.mean([value(f"{stem}{i}.{arm}.{g}") for i in range(len(r.KEYS))])
    a = [value("G0")]+[score("Live",g) for g in range(1,7)]
    growth = np.diff(a)>0
    chain = any(growth[k:k+3].all() for k in range(4))
    switches = [g for g in range(1,7) if a[g]>max(score("Fork0",g),score("Fork1",g))]
    controls = [value(k) for k in ("G0","Narrow","Wide","High",stem+"ridge")]
    controls.extend(score(k,6) for k in ("Frozen","First","Wide"))
    swap = float(sum(a[g]-score("Swap",g) for g in range(1,7)))
    return dict(curve=a,chain=chain,switches=switches,swap=swap,
                control=max(controls),alignment=bool(
                    chain and len(switches)>=2 and swap>0 and a[-1]>max(controls)))


def main():
    start = perf_counter()
    locked = r.OUT.read_bytes()
    fit = json.loads(locked)
    if sha256(z.OUT.read_bytes()).hexdigest()!=fit["lock"]:
        raise ValueError("missing fit parent")
    archive,raw = bank(KEY)
    data = z.decode(raw)
    ids,picks,summaries = {},[],[]
    registered = {}
    for name,actions in assignments(fit,data).items():
        tag = tuple(actions)
        if tag not in registered:
            registered[tag] = len(picks)
            picks.append(actions.tolist())
            summaries.append(evaluate(data,actions))
        ids[name] = registered[tag]
    lookup = {k:summaries[j] for k,j in ids.items()}
    checks = {m:screen(m,lookup) for m in ("strong","blind")}
    result = dict(key=KEY,fit=sha256(locked).hexdigest(),archive=archive,data=raw,ids=ids,
                  picks=picks,rows=summaries,checks=checks,seconds=perf_counter()-start)
    print(len(picks),checks,result["seconds"])
    with OUT.open("x") as dst:
        print(json.dumps(result,separators=(",",":"),allow_nan=False),file=dst)


if __name__=="__main__":
    main()
