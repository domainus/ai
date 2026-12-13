"""Public reset and one-step substitutions. Never called by the proposer."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import clinic, rollout_learn as learn, rollout_rule as r
from .clinic_screen import RUNG, evaluate
from .domain import HERE


def reset(school, history):
    plans = {"G0":r.INITIAL,"residual":learn.constant(r.RESIDUAL)}
    plans.update({arm:learn.programs(rows)[-1] for arm,rows in history.items() if arm!="self"})
    for j,row in enumerate(history["self"],1):
        plans[f"G{j}"] = tuple(map(tuple,row["program"]))
        for name,entry in row["forks"].items():
            plans[f"{name}{j}"] = tuple(map(tuple,entry["program"]))
    fitted = {plan:school.apply(plan) for plan in dict.fromkeys(plans.values())}
    return plans,{name:fitted[plan] for name,plan in plans.items()}


def screen(plans, measured, means, tape):
    path = [measured[f"G{g}"] for g in range(7)]
    rates = np.array([s["pooled"] for s in path])
    alternatives = [measured[name] for name in ("static","first","flat","residual","G0")]
    advantage = rates[-1]-np.max([s["pooled"] for s in alternatives],0)
    gain = np.diff(rates,axis=0)
    updates = {x for j in range(1,7) for pair in plans[f"G{j}"] for x in pair}
    authored = {x[:-1] for row in tape for x in row["raw"]}-{r.RESIDUAL,r.START}
    effects = {name:[means[f"G{g}"]-means[f"{name}{g}"] for g in range(1,7)]
               for name in ("tail","ref","both")}
    diffs = np.array(effects["both"][1:])
    old, new = [np.array(s["counts"])>0 for s in (path[0],path[-1])]
    passed = dict(growth=bool(((gain[:,:2]>0).sum(0)>=3).all()),
                  margins=bool((advantage[:2]>=.02).all()),
                  depth=path[-1]["depth"][0]>max(s["depth"][0] for s in alternatives),
                  retained=bool(rates[-1,2]>=rates[0,2]),
                  authored=bool(authored&updates),causal=bool((diffs>0).sum()>=3 and diffs.mean()>0))
    return dict(gates=passed,pass_screen=all(passed.values()),effects=effects,
                learned=sorted(updates&authored),advantage=advantage.tolist(),
                new=int((new&~old).sum()),lost=int((old&~new).sum()))


def main(key=8002):
    clock = perf_counter()
    file = HERE/f"rollout-programs-{key}.json"
    record = json.loads(file.read_bytes())
    if record["public"]!=key:
        raise ValueError("wrong training file")
    for name,code in record["inputs"]["sources"].items():
        if sha256((HERE/name).read_bytes()).hexdigest()!=code:
            raise ValueError(name)
    u = clinic.labs((key,"reset"),learn.LABS,learn.DIM)
    school = r.School(clinic.generate((key,"reset-fit"),u,*learn.TRAIN))
    unique = {}
    outputs = {}
    ids = {}
    for mode,h in record["history"].items():
        plans, vectors = reset(school,h)
        means = {n:float(learn.alignment(w,u).mean()) for n,w in vectors.items()}
        ids[mode] = {}
        for label,w in vectors.items():
            if label.startswith(("tail","ref","both")):
                continue
            digest = sha256(w.tobytes()).hexdigest()
            ids[mode][label] = digest
            unique[digest] = (w,"gap")
        outputs[mode] = (plans,means)
    print("distinct solver batches",len(unique),flush=True)
    raw = evaluate(key,u,unique)
    summary = {}
    for mode,(plans,means) in outputs.items():
        metrics = {n:raw[h] for n,h in ids[mode].items()}
        verdict = screen(plans,metrics,means,record["tape"])
        print(mode,verdict,flush=True)
        for arm,row in metrics.items():
            print(mode,arm,row["hits"],[round(x,5) for x in row["pooled"]],row["depth"],flush=True)
        summary[mode] = dict(verdict,align=means)
    output = dict(public=key,programs=sha256(file.read_bytes()).hexdigest(),seconds=perf_counter()-clock,
                  rungs=RUNG,logical=len(ids)*len(ids["blind"]),ids=ids,output=summary,results=raw)
    with (HERE/f"rollout-reset-{key}.json").open("x") as fd:
        json.dump(output,fd,allow_nan=False,separators=(",",":"))
        fd.write("\n")


if __name__=="__main__":
    main()
