"""Single-use public transfer after the teacher library is saved."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import conventions as cv, crew, gradient_trial as gt, recode_learn as l
from . import recoding as r, recoding_compiler as cc
from .domain import HERE, seed
from .market_trial import save
from .pilot import digest
from .profile_batch import unit

SCHOOLS = 96
EXAMPLES = 48
RUNGS = (16,20,24,28,32,36)
CONTROLS = ("G0","first","static","flat","fixed_all","fixed_select","swap","raw","extra","none")


def replay(key, mode, records, truth):
    fit, jury, oracle = l.exercise(key)
    privileged = oracle if mode == "strong" else None
    y0,v0 = l.evidence(l.EMPTY,fit,jury,privileged)
    out = []
    for g, row in enumerate(records[1:], 1):
        state = records[g-1]["installed"]
        y,v = l.evidence(state,fit,jury,privileged)
        arms = {}
        for a, training, grading in (("start",y0,v0),("tests",y,v0),("jury",y0,v),("live",y,v)):
            child, result = l.round_of(state,"self",fit,jury,training,grading,row["raw"])
            if a == "live" and any(digest(val) != digest(row[k]) for k,val in result.items()):
                raise ArithmeticError("replay mismatch")
            arms[a] = dict(fidelity=float(cc.fidelity(truth,child).mean()),
                           proposal=float(cc.fidelity(truth,result["proposed"]).mean()),
                           installed=child, selected=result["selection"]["picks"])
        out.append(arms)
    return out


def books(record):
    libraries = {"G0":l.EMPTY, "joint":record["joint"][-1]}
    for mode,study in record["data"].items():
        tags = {f"G{i}":row["installed"] for i,row in enumerate(study["history"]["self"],1)}
        tags.update({k:h[-1]["installed"] for k,h in study["history"].items() if k!="self"})
        tags.update(study["controls"])
        libraries.update({mode+"/"+tag:p for tag,p in tags.items()})
    return {a:tuple(book) for a,book in libraries.items()}


def replacements(key, language, variants, n=SCHOOLS):
    programs = [r.targets(seed(key,"child",i),language) for i in range(n)]
    data = [r.teaching(seed(key,"replace",i),new,EXAMPLES,r.BASE+language)
            for i,new in enumerate(programs)]
    words = np.vstack([s.word for s,_ in data])
    truth = np.vstack([t for _,t in data])
    posterior = {"true":programs}
    summary = {}
    for actor in sorted(set(variants.values()), key=str):
        labels = np.vstack([cc.teach(s,cc.codebook(actor)) for s,_ in data])
        fitted = cc.compile_all(words, labels)
        score = cc.fidelity(sum(programs,()), fitted)
        m = max(1,np.count_nonzero(labels))
        metrics = dict(known=float(cc.fidelity(language,actor).mean()),
                       supplied=int(np.count_nonzero(labels)),
                       errors=int((labels*truth < 0).sum()), purity=float((labels*truth>0).sum()/m),
                       learned=float(score.mean()), exact=int((score==1).sum()))
        split = [fitted[i:i+l.K] for i in range(0,len(fitted),l.K)]
        for a,p in variants.items():
            if p == actor:
                posterior[a] = split
                summary[a] = metrics
    for mode in l.MODES:
        child = posterior[mode+"/G6"]
        posterior[mode+"/swap"] = child[-1:]+child[:-1]
    return posterior, summary


def lesson(key, depth, true):
    rng = np.random.default_rng(key)
    peer = rng.integers(cv.SOURCES, size=(cv.SOURCES,cv.PROBES,depth))
    audit, mask = r.sample(rng,true,cv.SOURCES,peer)
    panel = cv.school(seed(key,"votes"), 1)
    coded = panel.replies[0]*mask.prod(-1)
    return panel,audit,coded,mask


def advise(audit,coded,language):
    decoded = r.bind(audit,language)
    usable = coded*decoded.prod(-1)
    signs = np.sign(usable.sum(-1))
    return signs, decoded


def job(key, depth, programs):
    panel, audit, coded, mask = lesson(key,depth,programs["true"])
    estimates = {}
    stats = {}
    unique = {}
    for a, lang in programs.items():
        if lang not in unique:
            unique[lang] = advise(audit,coded,lang)
        signs,decoded = unique[lang]
        votes = (signs*panel.conventions[0])
        stats[a] = [int(np.count_nonzero(decoded)),int((decoded*mask < 0).sum()),
                    int(abs(votes).sum()),int((votes < 0).sum())]
        estimates[a] = signs
    estimates["raw"] = cv.diagnose(coded)
    students = {a:unit(cv.train(panel.lessons,signs[None]))[0] for a,signs in estimates.items()}
    students["none"] = students["extra"] = np.zeros(cv.D)
    return (seed(key,"jobs"),panel.u[0],students,RUNGS,{"extra":4}), stats


def screen(mode, summary, forks):
    def get(a,k="1",field="mean"):
        name = mode+"/"+a if mode+"/"+a in summary else a
        return summary[name]["passes"][k][field]
    d = get("G6",field="d")
    growth = {}
    for k in ("1","4"):
        values = [get(f"G{i}",k) for i in range(7)]
        growth[k] = sum(a<b for a,b in zip(values,values[1:]))
    effects = [p["live"]["fidelity"]-p["start"]["fidelity"] for p in forks]
    margin = {a: [get("G6",k)-get(a,k) for k in ("1","4")]+[d-get(a,field="d")]
              for a in CONTROLS}
    ok = (min(growth.values())>=3 and get("G6","16")>=get("G0","16") and sum(effects)>0
          and all(min(row[:2])>=.02 and row[2]>0 for row in margin.values()))
    return dict(growth=growth,margin=margin,effects=effects,passed=ok)


def main():
    key = l.KEY
    source = HERE/f"recode-library-{key}.json"
    lock = HERE/f"recode-children-{key}.json"
    dest = HERE/f"recode-hits-{key}.json"
    if lock.exists() or dest.exists():
        raise FileExistsError("spent")
    tic = perf_counter()
    record = json.loads(source.read_text())
    if record["key"]!=key or any(sha256((HERE/n).read_bytes()).hexdigest()!=h
                                 for n,h in record["sources"].items()):
        raise ArithmeticError("training code changed")
    language = r.targets(key)
    forks = {m:replay(key,m,study["history"]["self"],language)
             for m,study in record["data"].items()}
    variants = books(record)
    programs, summary = replacements(key,language,variants)
    for a,row in summary.items():
        print(a,round(row["known"],3),row["supplied"],row["exact"])
    save(lock, dict(parent=digest(record), code=sha256((HERE/"recode_transfer.py").read_bytes()).hexdigest(),
                    language=language, forks=forks, programs=programs, metrics=summary,
                    seconds=perf_counter()-tic))
    print("committed",round(perf_counter()-tic,2))
    score_file(key,lock,dest)


def score_file(key, lock, dest):
    tic = perf_counter()
    payload = json.loads(lock.read_text())
    states = payload["programs"]
    fields, diagnostics = [], []
    for i in range(SCHOOLS):
        instance = {a:tuple(ws[i]) for a,ws in states.items()}
        task, diag = job(seed(key,"challenge",i),cv.DEPTHS[i%3],instance)
        fields.append(task)
        diagnostics.append(diag)
    crew.kernel()
    with ThreadPoolExecutor(7) as pool:
        scores = gt.solve(pool,fields,RUNGS)
    verdicts = {m:screen(m,scores,payload["forks"][m]) for m in l.MODES}
    grading = {n:sha256((HERE/n).read_bytes()).hexdigest()
               for n in ("recode_transfer.py","catalogue.py")}
    save(dest,dict(lock=digest(payload),grading=grading,summary=scores,keys=["issued","errors","sources","wrong"],
                   recodings=diagnostics, gates=verdicts, seconds=perf_counter()-tic))
    for a,row in scores.items():
        print(a,row["work"][0],[round(p["mean"],4) for p in row["passes"].values()],
              row["passes"]["1"]["d"])
    print(verdicts,perf_counter()-tic)


def finish_7902():
    """Only the preserved e131795 child programs. No training or selection."""
    lock = HERE/"recode-children-7902.json"
    if sha256(lock.read_bytes()).hexdigest() != "43d316902706302d0ca229221079b9db832e0ba39cef0378d571e7aeaf2bb6f4":
        raise ArithmeticError("different children")
    score_file(7902, lock, HERE/"recode-hits-7902.json")


if __name__ == "__main__":
    main()
