"""Public arithmetic and paired controls for a single omitted comparison."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from random import Random
import time

from . import comparator_search as native
from .domain import HERE
from .fault import Fault,execute,suffix
from .fault_clause import compile_fault,holds,multiplicity
from .fault_count import count_two

KEY=9291
OUT=HERE/f"fault-{KEY}.json"


def matchings(wires):
    if not wires:
        yield ()
        return
    i,*rest=wires
    yield from matchings(rest)
    for j in rest:
        for other in matchings([t for t in rest if t!=j]):
            yield ((i,j),)+other


def exhaustive(n):
    words=list(product(range(2),repeat=n))
    targets=[y for y in words if y!=tuple(sorted(y))]
    for y in targets:
        gates=list(suffix(y,complete=True))
        for x in words:
            bad=execute(x,gates[:-1])
            good=execute(bad,gates[-1:])
            if (bad!=tuple(sorted(x)))!=(x==y) or good!=tuple(sorted(x)):
                raise ArithmeticError("bad omission")
    patterns=0
    if n<=6:
        for pair in product(matchings(range(n)),repeat=2):
            solutions=Counter(map(Fault(pair,targets[0]).prefix,words))
            for y in targets:
                if count_two(Fault(pair,y))!=solutions[y]:
                    raise ArithmeticError("transfer matrix")
                patterns+=1
    return dict(n=n,targets=len(targets),suffix=len(words)*len(targets),two=patterns)


def generate(rng,v,m):
    return [tuple(rng.choice((-1,1))*rng.randint(1,v)
                  for _ in range(rng.choice((1,2,3,3)))) for _ in range(m)]


def check_formula(rng):
    total=Counter()
    timers=Counter()
    run=Counter()
    for variables in range(2,8):
        for _ in range(32):
            cnf=generate(rng,variables,2*variables)
            e=compile_fault(cnf,perfect=True)
            p=e.program
            network=p.as_network()
            assignments=[]
            for truth in product(range(2),repeat=len(set(e.order))):
                a=dict(zip(sorted(set(e.order)),truth))
                if all(any(holds(l,a) for l in c) for c in cnf):
                    x=e.encode(a)
                    if e.decode(x)!=a or not p.confirms(x):
                        raise ArithmeticError("forward")
                    assignments.append(a)
            total["sat" if assignments else "unsat"]+=1
            total["assignments"]+=len(assignments)
            keys=[rng.getrandbits(64)]
            for policy in ("early","late","tight","any","sure"):
                start=time.perf_counter()
                xs,res=native.solve(network,keys,order=policy,limit=4*p.n)
                timers[policy]+=time.perf_counter()-start
                verdict,calls,reads=map(int,res[0,:3])
                if verdict==1:
                    a=e.decode(xs[0])
                    if not p.confirms(xs[0]) or a not in assignments:
                        raise ArithmeticError("reverse")
                elif verdict==0 and assignments:
                    raise ArithmeticError("invalid impossibility")
                run[policy,"hit" if verdict==1 else "empty" if not verdict else "timeout"]+=1
                run[policy,"branches"]+=calls
                run[policy,"mask_reads"]+=reads
    return dict(counts=total,search={k:dict(seconds=timers[k],
                **{j:c for (i,j),c in run.items() if k==i}) for k in timers})


def fibers():
    # All ordered three-occurrence formulas on two names, including repeats.
    tally=Counter()
    for raw in product((1,-1,2,-2),repeat=3):
        for sizes in ((3,),(1,2),(2,1),(1,1,1)):
            clauses=[]
            i=0
            for n in sizes:
                clauses.append(raw[i:i+n])
                i+=n
            e=compile_fault(clauses)
            names=sorted(set(e.order))
            wanted=Counter()
            for q in product((0,1),repeat=len(names)):
                wanted[q]=multiplicity(clauses,dict(zip(names,q)))
            got=Counter()
            for x in product((0,1),repeat=15):
                if e.program.reject(x):
                    a=e.decode(x)
                    got[tuple(a[j] for j in names)]+=1
            if got!=wanted:
                raise ArithmeticError("fiber")
            tally["programs"]+=1
            tally["words"]+=2**15
            tally["failures"]+=sum(got.values())
    return tally


if __name__=="__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    sources=("domain.py","comparator.py","comparator.cpp","comparator_search.py",
             "fault.py","fault_count.py","fault_clause.py","fault_check.py")
    result=dict(key=KEY,sources={x:sha256((HERE/x).read_bytes()).hexdigest() for x in sources})
    native.native()
    result["formulas"]=check_formula(Random(KEY))
    print(result["formulas"],flush=True)
    result["exhaustive"]=[exhaustive(n) for n in range(2,9)]
    print(result["exhaustive"],flush=True)
    result["fibers"]=fibers()
    print(result["fibers"],flush=True)
    with OUT.open("x") as fd:
        print(json.dumps(result,sort_keys=True,allow_nan=False,indent=2),file=fd)
