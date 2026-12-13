"""Separate exact-rational Bellman calculation for one public sharp witness."""

from functools import lru_cache
from fractions import Fraction as Q
import json
from math import prod

from .domain import HERE


def raw(increments,reports,budget):
    # Include tested wins as a one-point posterior. Track posterior vectors.
    world = tuple(tuple(map(int,c)) for c in increments)
    weights = [(len(row),sum(row)) for row in world]
    if not all(n and total>0 for n,total in weights):
        raise ValueError("missing mass")
    job = [tuple(i for i,flag in enumerate(row) if flag) for row in reports]

    @lru_cache(None)
    def terminal(state):
        probs = [Q(row[0],sum(row)) for row in state]
        return sum(prod(probs[i] for i in a) for a in job)/len(job)

    @lru_cache(None)
    def values(state,b):
        # Greedy evaluates the immediate posteriors. Planner i+1 acts on
        # planner i's cost to go. The last planner uses direct backward induction.
        if b==0:
            return (terminal(state),)*(budget+1)
        trials = []
        for i,items in enumerate(state):
            if len(items)==1:
                continue
            plus = state[:i]+((1,),)+state[i+1:]
            minus = state[:i]+(items[1:],)+state[i+1:]
            x = Q(items[0],sum(items))
            ya = (terminal(plus),)+values(plus,b-1)
            yb = (terminal(minus),)+values(minus,b-1)
            trials.append([u*x+v*(1-x) for u,v in zip(ya,yb)])
        if not trials:
            return (terminal(state),)*(budget+1)
        return tuple(max(trials,key=lambda v:v[j])[j+1] for j in range(budget))+(
            max(v[-1] for v in trials),)

    result = values(world,budget)
    terminal.cache_clear()
    values.cache_clear()
    return result


def extract():
    from . import workload as w
    cards = w.bank(9011,128)
    p = w.exercise(9012,cards,8,8,5,8)
    return dict(installation=4,budget=6,reports=p.incidence[4].astype(int).tolist(),
                increments=[cards[i].mass.tolist() for i in p.stream[4]])


def check(data):
    row = json.loads((HERE/"workload-public-9011.json").read_text())["cells"]["5"][data["installation"]]
    exact = raw(data["increments"],data["reports"],data["budget"])
    if exact!=tuple(Q(v,row["denominator"]) for v in row["values"][2:8]+[row["values"][-1]]):
        raise ValueError("policy mismatch")
    return [str(x) for x in exact]


if __name__=="__main__":
    item = extract()
    item["values"] = check(item)
    print(item["values"])
    with (HERE/"workload-witness.json").open("x") as f:
        print(json.dumps(item,separators=(",",":")),file=f)
