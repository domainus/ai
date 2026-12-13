"""Exact joint calibration on small SQL installations. Integer value propagation."""

from collections import Counter
from functools import cache
from math import prod

import numpy as np

from . import workload as w


def solve(increments,templates,horizon):
    """Value numerators include latent completions on all *uncertified* streams."""
    mass = [list(map(int,c)) for c in increments]
    n = len(mass)
    jobs = [list(e) for e in templates]
    if (not n or not jobs or horizon<1 or any(not c or min(c)<=0 for c in mass)
            or any(len(e)!=n or not all(v in (0,1) for v in e) for e in jobs)):
        raise ValueError("calibration problem")
    suffix = [[sum(c[t:]) for t in range(len(c))] for c in mass]
    degree = [sum(map(int,col)) for col in zip(*jobs,strict=True)]
    # All scores use exactly the same feasible actions, horizon, and tie order.
    # Slots: current terminal, degree, immediate gain, and successive policy updates.
    calls = Counter()

    @cache
    def visit(state,b):
        calls[b] += 1
        now = [1 if t<0 else c[t] for t,c in zip(state,mass)]
        den = [1 if t<0 else c[t] for t,c in zip(state,suffix)]
        base = sum(prod(x if flag else d for x,d,flag in zip(now,den,e)) for e in jobs)
        options = []
        if b:
            for i,t in enumerate(state):
                if now[i]==den[i]:
                    continue
                yes = visit(state[:i]+(-1,)+state[i+1:],b-1)
                no = visit(state[:i]+(t+1,)+state[i+1:],b-1)
                options.append((degree[i],tuple(now[i]*v+l for v,l in zip(yes,no))))
        if not options:
            return (base,)*(horizon+4)
        # q[k]: value if this choice is followed by continuation k.
        by_degree = max(options,key=lambda item:item[0])[1][1]
        q = [cell for _,cell in options]
        record = [base,by_degree,max(q,key=lambda h:h[0])[2]]
        for j in range(3,horizon+3):
            record.append(max(q,key=lambda h:h[j-1])[j])
        record.append(max(h[-1] for h in q))
        if not (base<=record[2] and
                all(a<=b1 for a,b1 in zip(record[2:],record[3:])) and
                record[b+1]==record[-1]):
            raise ArithmeticError("policy improvement")
        return tuple(record)

    v = visit((0,)*n,horizon)
    d = prod(map(sum,mass))*len(jobs)
    visit.cache_clear()
    return dict(denominator=d,values=v,states=sum(calls.values()))


def screen(key,n,k,m,horizon,count):
    cards = w.bank(key,128)
    data = w.exercise(key+1,cards,count,n,k,m)
    out = []
    for stream,inc in zip(data.stream,data.incidence,strict=True):
        row = solve([cards[i].mass for i in stream],inc.tolist(),horizon)
        out.append(row)
    return out


def averages(rows):
    return np.mean([[v/x["denominator"] for v in x["values"]] for x in rows],0)
