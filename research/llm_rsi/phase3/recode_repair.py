"""Post hoc. Change a single offered sketch, replay the last two decisions."""
import json
from hashlib import sha256
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import recoding as r, recoding_compiler as c, recode_learn as l, recode_transfer as t
from . import recode_writer as q, gradient_trial as gt, crew
from .domain import HERE, seed
from .market_trial import save
from .pilot import digest


def flag(words, labels, sketches):
    # Read only the same five training numbers as Qwen.
    peaks = abs(q.WALSH[:,words]@labels)
    by_order = [int(peaks[q.ORDERS==k].max()) for k in range(1,6)]
    if by_order[4] > max(by_order[:4]) and "A" not in sketches:
        sketches = sketches[:2]+"A"
    return by_order, sketches


def intervene(history, mode, fixed, repair):
    key = history["key"]
    lessons, jury, gold = l.exercise(key)
    log = history["data"][mode]["history"]["self"]
    state = tuple(log[3]["installed"])
    steps = []
    for row in log[4:]:
        teacher = l.EMPTY if fixed else state
        train, check = l.evidence(teacher, lessons, jury, gold if mode=="strong" else None)
        offers = [flag(w,y,s) for w,y,s in zip(lessons.word,train,row["raw"],strict=True)]
        raw = [s for _,s in offers] if repair else row["raw"]
        state, result = l.round_of(state,"self",lessons,jury,train,check,raw)
        if not fixed and not repair and digest(state)!=digest(row["installed"]):
            raise ArithmeticError("no-intervention mismatch")
        steps.append(dict(**result, peaks=[a for a,_ in offers], raw=raw,
                          fidelity=float(c.fidelity(r.targets(key),state).mean())))
    return steps


def main():
    clock = perf_counter()
    key = l.KEY
    history, child, terminal = [json.loads((HERE/f"recode-{t}-{key}.json").read_text())
                                for t in ("library","children","hits")]
    if digest(child)!=terminal["lock"] or child["parent"]!=digest(history):
        raise ArithmeticError("unmatched records")
    records = {}
    panels = {"two":tuple(history["joint"][2])}
    language = r.targets(key)
    for m in l.MODES:
        for fix in (False,True):
            for patch in (False,True):
                k = f"{m}/"+("static" if fix else "live")+("/patch" if patch else "/same")
                record = intervene(history,m,fix,patch)
                print(k,[(s["selection"]["picks"],round(s["fidelity"],4)) for s in record])
                records[k] = record
                panels[k] = record[-1]["installed"]
    refs = {m+"/G6":panels[m+"/live/same"] for m in l.MODES}
    children, results = t.replacements(key,language,panels | refs)
    for mode in l.MODES:
        del children[mode+"/swap"], children[mode+"/G6"], results[mode+"/G6"]
    reuse = {a:next((b for b,p in child["programs"].items() if digest(codes)==digest(p)),None)
             for a,codes in children.items()}
    extra = {k:w for k,w in children.items() if reuse[k] is None}
    print("reuse",reuse)
    scores = {}
    if extra:
        jobs = []
        for i in range(t.SCHOOLS):
            programs = {a:tuple(v[i]) for a,v in extra.items()}
            programs["true"] = tuple(children["true"][i])
            task,_ = t.job(seed(key,"challenge",i),cv_depth(i),programs)
            jobs.append(task)
        crew.kernel()
        with ThreadPoolExecutor(5) as pool:
            scores = gt.solve(pool,jobs,t.RUNGS)
        for a in ("true","none","extra","raw"):
            if digest(scores[a]) != digest(terminal["summary"][a]):
                raise ArithmeticError("unmatched jobs")
            del scores[a]
    for a in panels:
        s = scores[a] if reuse[a] is None else terminal["summary"][reuse[a]]
        print(a,results[a]["exact"],s["work"][0],s["passes"]["1"]["d"])
    save(HERE/f"recode-repair-{key}.json",dict(parent=digest(terminal), replay=records,
         children={a:digest(v) for a,v in children.items()},reuse=reuse,metrics=results,
         scores=scores,code=sha256((HERE/"recode_repair.py").read_bytes()).hexdigest(),
         seconds=perf_counter()-clock))


def cv_depth(i):
    return t.cv.DEPTHS[i%len(t.cv.DEPTHS)]


if __name__ == "__main__":
    main()
