"""32B. Can fixed graph inference produce enough checked lessons on its own?"""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import belief, curator as c, curator_path as path, curator_reset as reset
from .domain import HERE

KEY, PANELS = 8811, 96
ARMS = ("fixed", "gap", "messages", "both", "live", "adaptive")
OUT = HERE / f"belief-{KEY}.json"


def collect(seed, truth):
    states = dict.fromkeys(ARMS, c.START)
    tapes, history = {}, []
    for g in range(path.STEPS):
        lab, planted, _ = c.exercises((seed,g), truth, path.N)
        single = belief.views(lab, c.START)
        rows, timing = {}, {}
        clock = perf_counter()
        informed = belief.beliefs(lab.graph, single)
        timing["static_messages"] = perf_counter()-clock
        for a in ARMS:
            w = states[a]
            clock = perf_counter()
            if a == "adaptive":
                score = belief.beliefs(lab.graph, belief.views(lab, w))
            elif a == "live":
                score = belief.views(lab, w)
            elif a in ("messages","both"):
                score = informed
            else:
                score = single
            paths, work = belief.search(lab.graph, score, gap=a in ("gap","both","adaptive"))
            ans = paths[:,0]
            examples = lab.lessons(ans)
            fresh = c.Tape(examples.reports, c.unit(examples.moment()))
            tape = tapes[a].append(fresh) if g else fresh
            trial = path.fit(tape, w)
            states[a], tapes[a] = trial, tape
            row = dict(rule=c.digest(trial), used=int(work.sum()), count=fresh.data.size,
                       planted=int((ans==planted).all(1).sum()), total=tape.data.size,
                       assignment=sha256(ans.tobytes()).hexdigest(),
                       evaluations=4*tape.data.size, alignment=float(trial@truth/c.ACTORS))
            rows[a] = row
            timing[a] = perf_counter()-clock
        history.append(dict(rows=rows, elapsed=timing))
        print(g+1, *(f"{a} {r['count']}/{r['alignment']:.3f}" for a,r in rows.items()))
    for a in ("fixed","gap","messages","both"):
        states[a+"_joint"] = path.fit(tapes[a],c.START,steps=24)
    return states, history


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    clock = perf_counter()
    truth = c.law(KEY)
    states, history = collect(KEY, truth)
    states.update(g0=c.START, known=truth)
    ids = {a:c.digest(x) for a,x in states.items()}
    clients = reset.clients(8812, PANELS, {ids[a]:x for a,x in states.items()}, truth)
    hits = {k:reset.numerators(clients[d]) for k,d in ids.items()}
    fixed = ["gap", "messages", "both"]
    static = [*fixed, *(a+"_joint" for a in fixed)]
    bypass = [k for k in static if (hits[k]>=hits["live"]).all()]
    step = hits["adaptive"]-hits["live"]
    result = dict(key=KEY, clients=clients, ids=ids, history=history, bypass=bypass,
                  adaptive_delta=step.tolist(), seconds=perf_counter()-clock,
                  source={p:sha256((HERE/p).read_bytes()).hexdigest()
                          for p in ("BELIEF.md","belief.py","belief_trial.py","curator.py",
                                    "curator_path.py","curator_reset.py","network.py",
                                    "network.cpp","clinic.py","domain.py")})
    with OUT.open("x") as f:
        print(json.dumps(result, allow_nan=False, separators=(",",":")),file=f)
    print(bypass, step, {k:int(h[0]) for k,h in hits.items()})


if __name__ == "__main__":
    main()
