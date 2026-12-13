"""One public trajectory per control. Only the trained recipe transfers."""
from dataclasses import dataclass
import json
from time import perf_counter

import torch as T

from . import split_graph as s, split_judge as v
from .domain import HERE
from .offspring import start

KEY = 8311
OUT = HERE/f"split-fit-{KEY}.json"
ARMS = ("self","static","first","fixed","uniform","random")
MODES = ("strong","blind")


@dataclass(frozen=True)
class Edit:
    theta: T.Tensor
    code: str = v.DEFAULT
    count: int = 0
    m: T.Tensor = None
    r: T.Tensor = None

    def summary(self):
        return dict(theta=self.theta.tolist(),code=self.code,count=self.count)


def advance(prev,drills,teacher,code,mode):
    x = prev.theta.clone().requires_grad_()
    m = r = T.zeros_like(x)
    if prev.count:
        m,r = prev.m,prev.r
    scores = []
    for i,drill in enumerate(drills,prev.count+1):
        goal = v.target(drill,teacher,code,mode)
        b = s.program(drill.lesson,x)
        score = (b*goal).sum()/v.WORLDS
        grad, = T.autograd.grad(score,x)
        scores.append([float(score.detach()),float(grad.norm())])
        grad = grad/grad.norm().clamp_min(1.)
        m,r = .8*m+.2*grad,.95*r+.05*grad.square()
        with T.no_grad():
            step = (m/(1-.8**i))/((r/(1-.95**i)).sqrt()+1.e-8)
            x.add_(v.LR*step)
    return Edit(x.detach(),code,i,m,r),scores


def evolution(mode,g,settings,menu,cal,drills,jury,judge):
    init = settings["init"]
    self = settings["self"]
    first = settings.get("g1",init)
    out = {}
    if mode=="direct":
        names = ["self"]
    else:
        names = list(ARMS)
        if g>=2:
            names += ["fork0","fork1","fork_code","fork_source"]
    for name in names:
        before = perf_counter()
        student = self if name.startswith("fork") else settings[name]
        teacher = dict(static=init,first=first,fork0=init,fork1=first,
                       fork_source=first).get(name,student)
        offers = menu["random" if name=="random" else "model"]
        codes = [student.code,v.DEFAULT,v.NONE]+offers
        score = {}
        if mode=="direct":
            code = v.NONE
        else:
            code,score = v.select(cal,teacher.theta,codes,mode)
            if name=="uniform":
                code = v.NONE
            if name=="fixed":
                code = v.DEFAULT
            if name=="fork_code":
                code = first.code
            if name=="fork_source":
                code = out["self"]["selected"]
        trial,scores = advance(student,drills,teacher.theta,code,mode)
        with T.no_grad():
            delta = s.program(jury.lesson,trial.theta)-s.program(jury.lesson,student.theta)
            margin = (delta*judge).sum((-1,-2))
            if not T.isfinite(margin).all():
                raise ArithmeticError("jury")
            keep = bool(margin.sum()>0)
        installed = trial if keep else student
        if not name.startswith("fork"):
            settings[name] = installed
        out[name] = dict(**installed.summary(),selected=code,grades=score,trial=scores,
                         gain=margin.tolist(),keep=keep,seconds=perf_counter()-before)
    if g==0:
        settings["g1"] = settings["self"]
    return out


def main():
    tick = perf_counter()
    base = start(["SPLIT.md"])
    writer = v.AuthorTests()
    trace = [writer.propose(KEY,g) for g in range(v.STEPS)]
    menus = [v.offer(KEY,g,x) for g,x in enumerate(trace)]
    result = dict(**base,key=KEY,trace=trace,setup=writer.setup,menus=menus,history={},costs=[])
    init = Edit(s.initial())
    modes = (*MODES,"direct")
    states = {mode:dict.fromkeys((*ARMS,"init"),init) for mode in modes}
    for g,menu in enumerate(menus):
        key = KEY,g
        t0 = perf_counter()
        cal = v.school((key,"probe"))
        drills = [v.school((key,"fit",i)) for i in range(v.FIT)]
        jury = v.school((key,"jury"),s.t.P)
        judges = {k:v.reference(key,jury,k) for k in MODES}
        result["costs"].append(perf_counter()-t0)
        for mode in modes:
            section = evolution(mode,g,states[mode],menu,cal,drills,jury,
                                judges.get(mode,judges["strong"]))
            result["history"].setdefault(mode,[]).append(section)
            print(g+1,mode,{k:v["selected"]+("+" if v["keep"] else "-")
                            for k,v in section.items()},round(perf_counter()-tick,2),flush=True)
    result["seconds"] = perf_counter()-tick
    with OUT.open("x") as dst:
        print(json.dumps(result,separators=(",",":"),allow_nan=False),file=dst)


if __name__=="__main__":
    main()
