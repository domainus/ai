"""Policy iteration with complementary report tests. Everything here is public."""

from contextlib import closing
from fractions import Fraction as Q
from functools import cache
from random import Random

from . import reporting as sql
from .domain import seed


def gain(r,j,w):
    """Expected net value of allocating j requests to a report missing r streams.

    Units are the forgone gains from j singletons, each worth 1 in expectation.
    """
    return Q(w*(2**j-1),2**r)-j


def policy(d,w,lengths):
    """Construct a planner at each revision by counterfactual continuations.

    Rows (r,b) have r unresolved report streams, b remaining requests and at
    least b singletons available. A tie keeps the smallest forced report count.
    """
    if min(d,w)<=0 or any(x<=0 for x in lengths):
        raise ValueError("planning problem")
    previous = {}
    paths = []
    for g,width in enumerate([1,*lengths]):
        actions = {}

        @cache
        def consume(r,b):
            if not r or not b:
                return 0
            a,t = actions[r,b]
            return a+consume(r-a,b-t)

        for r in range(1,d+1):
            for b in range(1,d+1):
                t = min(width,b)
                def value(a):
                    return gain(r,a+previous.get((r-a,b-t),0),w)
                best = max(range(min(r,t)+1),key=value)
                actions[r,b] = (best,t)
        previous = {(r,b):consume(r,b) for r,b in actions}
        paths.append(previous)
        consume.cache_clear()
    return paths


def truth(d,w,spent,draws):
    """Independent uniform guesses on unqueried streams, fixed hidden instance."""
    joint = 1-(1-Q(1,2**(d-spent)))**draws
    single = 1-Q(1,2**draws)
    aggregate = (joint*w+2*(d-spent+spent*single))/(w+2*d)
    return joint,aggregate


def curve(w=17,low=4,high=10,lengths=(1,)*6):
    rungs = range(low,high+1)
    trajectories = [policy(d,w,lengths) for d in rungs]
    rows = []
    for g in range(len(lengths)+1):
        spent = [p[g][d,d] for d,p in zip(rungs,trajectories)]
        joint,overall = [],[]
        for draws in (1,4,16):
            rates = [truth(d,w,a,draws) for d,a in zip(rungs,spent)]
            joint.append(sum(pair[0] for pair in rates)/len(rungs))
            overall.append(sum(pair[1] for pair in rates)/len(rungs))
        frontier = max((d for d,a in zip(rungs,spent) if truth(d,w,a,1)[0]>=Q(1,2)),default=0)
        rows.append(dict(spent=spent,frontier=frontier,joint=list(map(str,joint)),
                         overall=list(map(str,overall))))
    return rows


def sqlite_trial(key,d,spent):
    """Actually construct the SQL services and calibrate the prescribed split."""
    rng = Random(seed("binary-sql",key,d))
    specs,forms = [],[]
    for _ in range(2*d):
        base = "".join(rng.choices("ABCDEF",k=rng.randint(1,5)))
        obs = sql.facts(sql.fixture(base))
        specs.append(sql.Spec(tuple((j,obs[j]) for j in (1,2,5)),(3,rng.randrange(2))))
        forms.append((base,base+"N"))
    trained = set(range(spent))|set(range(d,2*d-spent))
    answer = []
    with closing(sql.connect()) as db:
        for i,(spec,pair) in enumerate(zip(specs,forms,strict=True)):
            if i in trained:
                index = int(not sql.accepted(db,[spec],[pair[0]]))
            else:
                index = rng.randrange(2)
            answer.append(pair[index])
        joint = sql.accepted(db,specs[:d],answer[:d])
        singles = [sql.accepted(db,[x],[y]) for x,y in zip(specs[d:],answer[d:])]
    correct = [s.accepts(y) for s,y in zip(specs,answer)]
    if (not all(correct[i] for i in trained)
            or joint!=all(correct[:d]) or singles!=correct[d:] or len(trained)!=d):
        raise ArithmeticError("SQL replay")
    return joint,sum(singles)
