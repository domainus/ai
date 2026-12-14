"""Exact public four-wire ablations of writing vs checking new equations."""

from collections import Counter
import json

from . import rewrite as r
from .domain import HERE


def bank(g,n,limit,visits,known,*,feedback=True,recheck=False):
    a=r.initial(g,n)
    original=r.conflicts(g,a,n,limit)
    used=set()
    rows=[]
    for _ in range(visits):
        p=r.conflicts(g,a,n,limit) if feedback else original
        pairs=sorted(p) if recheck else sorted(set(p)-used)
        fresh=len(set(p)-used)
        used.update(pairs)
        got=r.finish(g,a,pairs)
        # Keep one conclusion per input. Frozen reducer for the whole round.
        chosen={}
        for item in got:
            if item:
                u,v=item
                if u not in chosen or r.order(v)<r.order(chosen[u]):
                    chosen[u]=v
        if chosen.keys()&dict(a).keys():
            raise ArithmeticError("reduced word already has a rule")
        wins=known&chosen.keys()
        rows.append(dict(questions=len(pairs),fresh=fresh,added=len(chosen),
                         necessary=len(wins),lengths=dict(Counter(map(len,wins)))))
        if not chosen:
            break
        a+=tuple(sorted(chosen.items()))
    return rows


def table():
    g="ab"
    rules,words=r.basis(g,4)
    known=dict(rules).keys()-dict(r.initial(g,4)).keys()
    cases={}
    for width in (6,7,8):
        cases[width]={name:bank(g,4,width,10,known,feedback=live,recheck=again)
                      for name,live,again in (("once",True,False),("reuse",False,True),
                                              ("all",True,True))}
    initial=r.initial(g,4)
    largest=2*max(len(u) for u,v in initial)-1
    wide=bank(g,4,largest,1,known)[0]
    canonical=set(words)
    bfs=sum((w+bytes([i]))[1:] in canonical for w in words if len(w)<8 for i in range(6))
    return dict(uncapped=wide,bfs_to_eight=bfs,gates=g,elements=len(words),rules=len(rules),missing=len(known),
                sizes=dict(Counter(map(len,known))),rounds=cases)


if __name__=="__main__":
    results=table()
    for width,cases in results["rounds"].items():
        for name,series in cases.items():
            print(width,name,[x["necessary"] for x in series],sum(x["questions"] for x in series))
    with (HERE/"rewrite-census.json").open("x") as file:
        print(json.dumps(results,sort_keys=True),file=file)
