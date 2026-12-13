"""Public learning-rule search. Only short programs survive a change of world."""
from dataclasses import dataclass
from functools import cached_property
import json
from time import perf_counter

import numpy as np

from . import twins as t, twins_audit as audit
from .domain import HERE, seed
from .offspring import start
from .patches import Author

KEY, STEPS, FIT, JURY, PROBES = 8191, 6, 5, 4, 128
LOCK = HERE/f"twin-rules-{KEY}.json"
LINEAGES = ("self","static","first","expert","grid","random")
FROZEN = ("static","first","expert")
BRIEFS = ("Start with cautious votes.", "Strengthen late messages.",
          "Test a schedule with one very hot step.", "Reduce self-reinforcement.",
          "Look for support even with poor initial scores.", "Finish with a sharp consensus.")
GRID = [t.BASIC]+[c*4 for c in ("A4","B4","D4","E4","C2","C6")]


class Writer(Author):
    grammar = (t.LEVELS,t.GAIN)*4+("|"," ")
    distinct = ()
    window = 512

    def propose(self,key,g):
        text = f"""Design a four-step learning rule to extract information from a failed constraint search. Choose one option at each of 16 sites. Pairs must be linked. A planted solution maximizes hidden scores. Current scores are noisy and biased towards earlier predictions. Each step recomputes a distribution over options at each site by softmax(beta*score + gain*sum of compatible probability mass divided by link density). Start with softmax of the first beta times score. The final distribution minus the final score-only distribution weights feature vectors used to teach future searches.
Output four pairs of a letter then a digit. Letter sets beta A=0 B=.2 C=.4 D=.65 E=1 F=1.5 G=2.25 H=3. Digit 1..9 sets gain equal to digit/4. For example C4 gives beta .4 and gain 1. {BRIEFS[g]} Write the four pairs then |."""
        _,trace = self.draw(key,g,text)
        return trace


def menus(key,g,trace):
    codes = [s[:8] for s in trace["raw"]]
    if len(codes)!=6:
        raise ValueError("wrong menu")
    rng = np.random.default_rng(seed("twin-shuffle",key,g))
    random = ["".join(rng.choice(list(c)) for c in Writer.grammar[:8]) for _ in codes]
    return dict(model=[t.BASIC]+codes,grid=GRID,random=[t.BASIC]+random)


def practice(key,j,side):
    # Strip every simulator field at the boundary. No matching table enters a solve.
    return [z for z,_ in t.school(key,j,side)]


@dataclass
class Run:
    matrix: np.ndarray
    events: list
    branches: int
    hits: int


def train(rule,stream,record=False):
    s = np.zeros((t.D,t.D),np.float32)
    states,work,hits = [],0,0
    for z in stream:
        ev,_,cost = t.observe(z,t.readout(s))
        s = t.update(s,ev,rule)
        if record:
            states.append(ev)
        work += int(cost.sum())
        hits += int(ev.accepted.sum())
    return Run(t.readout(s),states,work,hits)


def tag(rule):
    return rule["code"],tuple(rule["weight"])


def pairmean(a,b):
    return float(np.mean(np.sum(a*b,axis=(-1,-2))/t.D))


def predict(x,matrix):
    return t.direction(t.frame.RHO*x+t.SINE*(x@matrix))


class Panel:
    """Shape (world, side, ...). Reuse only identical deterministic rollouts."""

    def __init__(self,streams,queries,record):
        self.streams = streams
        self.queries = queries
        self.record = record
        self.cache = {}

    def run(self,rule):
        name = tag(rule)
        if name not in self.cache:
            self.cache[name] = [train(rule,z,self.record) for z in self.streams]
        return self.cache[name]

    def matrices(self,rule):
        return np.stack([v.matrix for v in self.run(rule)]).reshape(-1,2,t.D,t.D)

    @cached_property
    def reference(self):
        raw = [audit.degree([(z,None) for z in stream]) for stream in self.streams]
        return np.stack(raw).reshape(-1,2,t.D,t.D)

    def scale(self,rule):
        a = self.matrices(rule)
        cross = pairmean(a,a[:,::-1])
        sense = pairmean(a,self.reference[:,::-1])
        return (1 if sense>=0 else -1)*max(.05,cross)**.5

    def account(self,rule):
        runs = self.run(rule)
        return [sum(v.hits for v in runs),sum(v.branches for v in runs)]


def panel(key,n,record):
    streams,truth = [],[]
    for i in range(n):
        name = key,i
        j = t.law(name)
        streams.extend(practice(name,j,s) for s in range(2))
        truth.append(j)
    rng = np.random.default_rng(seed("twin-probes",key))
    x = t.direction(rng.standard_normal((n,2,PROBES,t.D),dtype=np.float32))
    return Panel(streams,x,record),np.stack(truth)[:,None]


def targets(panel,teacher,scale,oracle):
    if oracle is not None:
        return np.broadcast_to(oracle,(len(oracle),2,t.D,t.D))
    return panel.matrices(teacher)[:,::-1]/scale


def candidates(runs,labels,codes):
    # Project each potential piece of evidence on a target from a different stream.
    stats = np.zeros((4,len(codes)))
    gram = np.eye(4)
    for run,a in zip(runs,labels.reshape(-1,t.D,t.D),strict=True):
        for ev in run.events:
            x = t.predictors(ev)
            y = ev.inputs.x@a
            z = np.stack([(t.right(ev,c)*y).sum(1) for c in codes],axis=1)
            gram += x.T@x
            stats += x.T@z
    w = np.linalg.solve(gram,stats).clip(0,1).T
    return [dict(code=c,weight=row.tolist()) for row,c in zip(w,codes,strict=True)]


def grade(jury,rule,labels):
    w = predict(jury.queries,jury.matrices(rule))
    y = t.frame.RHO*jury.queries+t.SINE*(jury.queries@labels)
    # Do not normalize a noisy target. Only the proposed learner must have unit output.
    return float(np.mean((w*y).sum(-1),dtype=float))


def contest(fit,jury,source,judge,menu,oracles):
    exact_fit,exact_jury = oracles
    scale = 1. if exact_fit is not None else fit.scale(judge)
    labels = targets(fit,judge,scale,exact_fit)
    rules = candidates(fit.run(source),labels,menu)
    goals = targets(jury,judge,scale,exact_jury)
    scores = [grade(jury,r,goals) for r in rules]
    return dict(scale=scale,scores=scores,winner=int(np.argmax(scores)),rules=rules,
                fit=fit.account(source),checks=[jury.account(r) for r in rules]),goals


def veto(jury,before,result):
    slate,goals = result
    score = grade(jury,before,goals)
    i = slate["winner"]
    ok = slate["scores"][i]>score
    return dict(**slate,before=score,control=jury.account(before),accepted=ok,
                program=slate["rules"][i] if ok else before)


def epoch(history,fit,jury,choices,oracles):
    last = {arm:history[-1][arm]["program"] if history else t.ZERO for arm in LINEAGES}
    first = history[0]["self"]["program"] if history else t.ZERO
    cache = {}

    def update(before,source,judge,kind="model"):
        index = tag(source),tag(judge),kind
        if index not in cache:
            cache[index] = contest(fit,jury,source,judge,choices[kind],oracles)
        return veto(jury,before,cache[index])

    live = last["self"]
    row = {"self":update(live,live,live)}
    for arm,teacher in zip(FROZEN,(t.ZERO,first,t.FIXED),strict=True):
        row[arm] = update(last[arm],teacher,teacher)
        row["fork_"+arm] = update(live,teacher,teacher)
    for arm in ("grid","random"):
        row[arm] = update(last[arm],last[arm],last[arm],arm)
    row["old_grade"] = update(live,live,first)
    row["old_source"] = update(live,first,live)
    return row


def main():
    clock = perf_counter()
    log = start(["TWIN_RULES.md"])
    writer = Writer()
    tape = [writer.propose(KEY,i) for i in range(STEPS)]
    history = dict(strong=[],blind=[])
    for g,trace in enumerate(tape):
        menu = menus(KEY,g,trace)
        fit,a = panel((KEY,g,"fit"),FIT,True)
        jury,b = panel((KEY,g,"jury"),JURY,False)
        for mode,rows in history.items():
            oracles = (a,b) if mode=="strong" else (None,None)
            row = epoch(rows,fit,jury,menu,oracles)
            rows.append(row)
            print(g+1,mode,[(arm,row[arm]["program"]["code"],row[arm]["accepted"],
                               round(max(row[arm]["scores"]),4)) for arm in LINEAGES],
                  round(perf_counter()-clock,2),flush=True)
        del fit,jury
    log.update(key=KEY,tape=tape,history=history,setup=writer.setup,fit=FIT,jury=JURY,
               probes=PROBES,seconds=perf_counter()-clock)
    with LOCK.open("x") as f:
        print(json.dumps(log,separators=(",",":"),allow_nan=False),file=f)


if __name__=="__main__":
    main()
