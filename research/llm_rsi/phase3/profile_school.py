"""Teach a reusable state update, with either all labels or only checked covers."""
from dataclasses import dataclass, field

import numpy as np

from . import dialects, profile_batch as pb, profile_rule as pr
from .domain import seed
from .patches import Author
from .pilot import digest

KEY=7502
D=12
N=24
MODES=("ceiling","checked")
ARMS=("self","static","first","all","linear","shuffle")
START=pr.baseline("coherent")
FULL=tuple(x+y for x in pr.BASIS for y in pr.GATES)


class Writer(Author):
    grammar=(pr.BASIS,pr.GATES,"|")
    distinct=()
    window=320

    def propose(self,key,g):
        prompt="""Design a numerical update for a solver that learns to infer useful profile directions from partial worker assignments. It repeats the SAME update three times. It predicts one log weight per worker. Suggest one score to amplify or damp when a global diagnostic changes. Coefficients are fitted from public examples.
Scores: L marginal log likelihood, H previous log weight, S similarity with profile estimated from this assignment, C similarity to the paired source profile transferred using other assignments, P excess inclusion probability, T contribution from the worker's own inclusion.
Diagnostics: Q concentration of inclusion probabilities, X agreement between current and transferred estimates, M magnitude of current estimate, N magnitude of transfer, D distance between estimates, F number of competing workers per slot scaled by 16.
Multiply one score by one diagnostic. Write the two letters then |. Choose a useful correction for unfamiliar workers, where profiles can sometimes agree with their own errors."""
        return self.draw(key,g,prompt)[1]


def program(trace):
    if len(trace["raw"])!=Writer.batch or any(
            len(t)!=3 or t[-1]!="|" or t[:2] not in FULL for t in trace["raw"]):
        raise ValueError("bad program")
    return tuple(dict.fromkeys(t[:2] for t in trace["raw"]))


def school(k,m):
    u=dialects.rotation(seed(k,"codebook"),D)
    return pb.one_school(seed(k,"pairs"),u,18,4,m,N)


def block(key,role,g,n):
    return [school(seed(key,role,g,i),14+(g+i)%5) for i in range(n)]


def attempts(task):
    (data,_),rule=task
    h,path=pr.trajectory(data,rule)
    y,work=data.solve(h)
    return path,y[:,0],work[:,0]


def run(pool,data,rules):
    distinct={r.key():r for r in rules}
    tasks=[(e,r) for r in distinct.values() for e in data]
    results=iter(pool.map(attempts,tasks))
    return {k:[next(results) for _ in data] for k in distinct}


def receipt(rows):
    outcomes=np.concatenate([w for _,_,w in rows])
    return dict(hits=outcomes[:,0].tolist(),work=outcomes.sum(0).tolist(),
                path=digest([digest_array(x) for p,_,_ in rows for pair in p for x in pair]),
                solutions=digest_array(np.concatenate([y for _,y,_ in rows])))


def digest_array(x):
    from hashlib import sha256
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def source_cost(data):
    return sum(p.cost for x,_ in data for p in x.pairs).tolist()


def targets(rows,data,mode):
    result=[]
    for (path,w,work),(x,y) in zip(rows,data,strict=True):
        if mode=="ceiling":
            result.extend(pr.examples(x,path,y,np.ones(x.n,bool)))
        elif mode=="checked":
            result.extend(pr.examples(x,path,w,work[:,0].astype(bool)))
        else:
            raise ValueError("bad teacher mode")
    return result


@dataclass
class Course:
    mode:str
    arm:str
    history:list=field(default_factory=lambda:[START])
    archive:list=field(default_factory=list)
    first:pr.Rule | None=None

    def teacher(self):
        if self.arm=="static":
            return START
        if self.arm=="first":
            return self.first or START
        return self.history[-1]

    def study(self,program,shuffled,rows,data):
        self.archive+=targets(rows,data,self.mode)
        code={"all":FULL,"linear":(),"shuffle":shuffled}.get(self.arm,program)
        rule=pr.fit(code,self.archive)
        if self.first is None:
            self.first=rule
        return rule


def train(pool,key,traces):
    agents={m+"/"+a:Course(m,a) for m in MODES for a in ARMS}
    fitted={START.key():START}
    code=()
    order=tuple(np.random.default_rng(seed(key,"permutation")).permutation(FULL).tolist())
    log=[]
    for g in range(1,7):
        code=tuple(dict.fromkeys(code+program(traces[g-1])))
        data=block(key,"train",g,3)
        jury=block(key,"jury",g,2)
        teachers={name:a.teacher() for name,a in agents.items()}
        rows=run(pool,data,teachers.values())
        candidates={name:a.study(code,order[:len(code)],rows[teachers[name].key()],data)
                    for name,a in agents.items()}
        fitted.update({r.key():r for r in candidates.values()})
        contest=list(candidates.values())+[a.history[-1] for a in agents.values()]
        grades=run(pool,jury,contest)
        scores={k:receipt(v) for k,v in grades.items()}
        updates={}
        for name,a in agents.items():
            old,new=a.history[-1],candidates[name]
            before,after=[scores[x.key()]["work"][0] for x in (old,new)]
            a.history.append(new if after>before else old)
            updates[name]=dict(teacher=teachers[name].key(),old=old.key(),proposal=new.key(),
                               before=before,after=after,installed=a.history[-1].key())
        log.append(dict(g=g,updates=updates,grades=scores,training={k:receipt(v) for k,v in rows.items()},
                        source=[source_cost(data),source_cost(jury)]))
        print(g,len(code),[(v["before"],v["after"]) for k,v in updates.items() if k.endswith("/self")])
    return {k:a.history for k,a in agents.items()},log,fitted


def reset(pool,key,teachers,trace):
    data=block(key,"reset",0,3)
    rows=run(pool,data,teachers.values())
    children={m:{k:pr.fit(program(trace),targets(r,data,m)) for k,r in rows.items()} for m in MODES}
    info=dict(actors={k:receipt(r) for k,r in rows.items()},source=source_cost(data))
    return children,info
