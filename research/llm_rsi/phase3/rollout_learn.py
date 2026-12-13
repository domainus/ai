"""Policy and verifier interventions on a learned calibration update. Public only."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import clinic, rollout_rule as r
from .domain import HERE, seed
from .offspring import start

LABS = 96
DIM = 28
TRAIN = (2,12,16)
ARMS = ("self","static","first","flat")
MODES = ("strong","blind")


def panels(key, role, count=LABS):
    truth = clinic.labs((key,role),count,DIM)
    def fresh(which):
        return r.School(clinic.generate((key,role,which),truth,*TRAIN))
    return fresh("learner"), fresh("critic"), truth


def alignment(left, right):
    return (left*right).sum(-1,dtype=np.float64)


def constant(word):
    return ((word,word),)*r.HORIZON


def repeat(words, key):
    pool = [r.START,r.RESIDUAL,*words]
    if len(pool)!=8:
        raise ValueError("six model offers required")
    rng = np.random.default_rng(seed(key,"flat"))
    variants = rng.choice(pool,size=(20,r.HORIZON,2))
    programs = [tuple(tuple(map(str,pair)) for pair in g) for g in variants]
    return [constant(x) for x in pool]+programs


def prefixes(school, current):
    w = school.data.blank()
    result = []
    for pair in current:
        state = school.confident(w)
        result.append((w,state))
        w = school.step(w,pair,state)
    return result


def alternatives(words, school, current, continuation, before):
    """The prefix does not change when the mentor changes. Recompute suffix states."""
    options, end = [], []
    for j,(w,context) in enumerate(before):
        candidates = (current[j],(r.RESIDUAL,)*2,*[(x,x) for x in words])
        options.append(candidates)
        result = []
        for pair in candidates:
            move = school.step(w,pair,context)
            result.append(school.apply(continuation[j+1:],move))
        end.append(result)
    return options, np.asarray(end)


def choose(labels, before, offered):
    choices, stats = [], []
    for (_, context), options, outcome in zip(before,*offered,strict=True):
        scores = alignment(outcome,labels)
        pooled = scores.mean(1)
        indices = []
        for group in (~context,context):
            objective = scores[:,group].sum(1)+16*pooled
            indices.append(int(np.argmax(objective)))
        stats.append(dict(ready=int(context.sum()), arg=indices,
                          means=pooled.round(6).tolist()))
        choices.append(tuple(options[w][i] for i,w in enumerate(indices)))
    return tuple(choices), stats


def reference(panel, critic, mode):
    _,fit,truth = panel
    estimated = fit.apply(critic)
    return truth if mode=="strong" else estimated


def verdict(current, proposal, jury, labels):
    school,_,_ = jury
    old = alignment(school.apply(current),labels).mean()
    new = alignment(school.apply(proposal),labels).mean()
    return dict(before=float(old), after=float(new), accepted=bool(new>old),
                proposal=proposal,program=proposal if new>old else current)


def one(mode, arm, teacher, current, fit, jury, draft, key):
    start_time = perf_counter()
    school = fit[0]
    before = prefixes(school,current)
    ref = reference(fit,teacher,mode)
    vref = reference(jury,teacher,mode)
    if arm=="flat":
        plans = repeat(draft,key)
        scores = [float(alignment(school.apply(p),ref).mean()) for p in plans]
        proposal = plans[int(np.argmax(scores))]
        stats = dict(scores=scores)
    else:
        offers = alternatives(draft,school,current,teacher,before)
        proposal,stats = choose(ref,before,offers)
    decision = verdict(current,proposal,jury,vref)
    decision.update(stats=stats,seconds=perf_counter()-start_time)
    if arm=="self":
        # Separate the ability to train a solver and the ability to grade it.
        begin = perf_counter()
        cold = alternatives(draft,school,current,r.INITIAL,before)
        blank = reference(fit,r.INITIAL,mode)
        baseline = reference(jury,r.INITIAL,mode)
        forks = {}
        for name,fix_tail,fix_ref in (("tail",True,False),("ref",False,True),("both",True,True)):
            other,_ = choose(blank if fix_ref else ref,before,cold if fix_tail else offers)
            forks[name] = verdict(current,other,jury,baseline if fix_ref else vref)
        decision.update(forks=forks,audit_s=perf_counter()-begin)
    return decision


def programs(history):
    return [r.INITIAL]+[tuple(map(tuple,row["program"])) for row in history]


def learn(key, tape, mode):
    output = {arm:[] for arm in ARMS}
    for g,draft in enumerate(tape,1):
        fit = panels(key,("train",g))
        jury = panels(key,("jury",g))
        for arm,results in output.items():
            path = programs(results)
            teacher = (path[-1] if arm=="self" else path[min(1,g-1)] if arm=="first"
                       else r.INITIAL)
            decision = one(mode,arm,teacher,path[-1],fit,jury,draft,(key,g))
            results.append(decision)
        print(mode,g,[(a,round(h[-1]["after"]-h[-1]["before"],4),h[-1]["accepted"])
                      for a,h in output.items()],flush=True)
    return output


def budget():
    sweeps = sum(range(1,r.HORIZON+1))*8
    if sweeps!=28*r.HORIZON:
        raise ArithmeticError("candidate sweep parity")
    return dict(per_revision_per_arm=dict(proposal_lab_sweeps=(sweeps+12)*LABS,
                jury_lab_sweeps=18*LABS,additional_self_audit=(sweeps+48)*LABS,
                model_rows=6,prompt_positions=6*r.Writer.window,
                output_positions=6*len(r.Writer.grammar)))


def main(key=8002):
    clock = perf_counter()
    record = start(["ROLLOUT.md"])
    writer = r.Writer()
    logs, draws = [], []
    for g in range(1,7):
        _,entry = writer.draw(key,g,r.request(g))
        codes = [x[:-1] for x in entry["raw"]]
        for code in codes:
            r.values(code)
        logs.append(entry)
        draws.append(codes)
        print("Qwen",g,codes,flush=True)
    output = {mode:learn(key,draws,mode) for mode in MODES}
    result = dict(public=key,inputs=record,setup=writer.setup,tape=logs,history=output,
                  seconds=perf_counter()-clock,budget=budget())
    path = HERE/f"rollout-programs-{key}.json"
    with path.open("x") as dest:
        json.dump(result,dest,allow_nan=False,separators=(",",":"))
        dest.write("\n")
    print("locked",sha256(path.read_bytes()).hexdigest(),result["seconds"])


if __name__=="__main__":
    main()
