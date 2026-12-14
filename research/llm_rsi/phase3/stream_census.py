"""Independent powerset check on small machines, plus a sharp size witness."""

from collections import Counter
from itertools import product

from . import stream_factor as sf


class Conflict(Exception):
    pass


def reference(target,first):
    # Follow every possible original history of a given visible output word.
    def closure(seeds):
        todo=list(seeds)
        reached=set(todo)
        for i,j in todo:
            for (k,a),(l,b) in zip(first.rows[i],target.rows[j],strict=True):
                if a:
                    continue
                if b:
                    raise Conflict
                if (k,l) not in reached:
                    reached.add((k,l))
                    todo.append((k,l))
        return frozenset(reached)

    def step(belief,a):
        dest=set()
        labels=set()
        for i,j in belief:
            for (k,x),(l,y) in zip(first.rows[i],target.rows[j],strict=True):
                if x==a:
                    dest.add((k,l))
                    labels.add(y)
        if len(labels)!=1:
            raise Conflict
        return closure(dest),labels.pop()

    try:
        return sf.make(first.arity,closure([(0,0)]),step).minimal()
    except Conflict:
        return None


def binary():
    letters=product(range(2),range(3))
    return {sf.Filter((r[:2],r[2:])).minimal() for r in product(letters,repeat=4)}


def guard(size,event):
    """Swap two message types after a specified count of one control symbol."""
    def step(q,a):
        y=7-a if q==size-1 and a>=3 else a
        return min(q+(a==event),size-1),y
    return sf.make(4,0,step)


def census():
    import json
    from .domain import HERE

    all_=binary()
    valid=[f for f in all_ if f.complete()]
    out=Counter()
    work=0
    for p in valid:
        for t in all_:
            r,cost=sf.divide(t,p)
            work+=cost
            if r!=reference(t,p) or (r is not None and sf.chain(p,r)!=t):
                raise ArithmeticError("residual mismatch")
            out[len(r.rows) if r is not None else 0]+=1
    h=512
    prog=sf.identity(2)
    stages=[]
    for i in range(h):
        stages.append(len(prog.rows)*4)
        prog=sf.chain(prog,sf.overflow(1))
    if prog!=sf.overflow(h):
        raise ArithmeticError("factored verifier")
    with (HERE/"stream-factor.json").open("x") as f:
        print(json.dumps(dict(targets=len(all_),divisors=len(valid),
              counts=out,edges=work,capacity=h,stage_edge_bound=sum(stages),
              peak_states_bound=2*h),sort_keys=True),file=f)


if __name__=="__main__":
    census()
