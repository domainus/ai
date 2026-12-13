"""One public revision cycle with exact, rotated and independent peer grading."""
from dataclasses import dataclass
import json
from time import perf_counter

import numpy as np

from . import assembler as a, twins as t, twins_learn as c
from .domain import HERE, seed
from .offspring import start

KEY, STEPS, WORLDS, VALID = 8211, 6, 6, 2
OUT = HERE/f"assembler-{KEY}.json"
ALPHA, NOISE = .96,.28
MODES = ("exact","split","peer")
LINEAGES = ("self","static","first","random")
PROFILES = (.25,.40,.55,.70,.80,.90)


def menu(key,g,trace):
    choices = c.menus(key,g,trace)
    return {m:a.offers(choices[m][1:]) for m in ("model","random")}


def lesson(x,noise,guide,edges):
    proxy = ALPHA*x+NOISE*noise
    if guide is None:
        w = NOISE*x-ALPHA*noise
    else:
        strength,score = guide
        w = (score-strength*proxy)/np.sqrt(1-strength**2)
    return proxy,edges,w


def guide(z,w,direction):
    h = (w*direction).sum(1).clip(-1,1)
    return ALPHA*h[:,None,None],t.scoring(z.field,direction)


@dataclass
class World:
    streams: list
    target: list
    noise: list
    simulated: list


def school(key):
    j = t.law(key)
    streams = [c.practice(key,j,s) for s in (0,1)]
    rng = np.random.default_rng(seed("assembler-noise",key))
    targets,noise,sim = [],[],[]
    for stream in streams:
        goals,eps,draw = [],[],[]
        for p,z in zip(PROFILES,stream,strict=True):
            y = c.predict(z.x,j)
            goals.append(y)
            e,u = rng.standard_normal((2,len(y),t.K,t.M),dtype=np.float32)
            eps.append(e)
            score = t.scoring(z.field,y)
            x = p*score+float(np.sqrt(1-p*p))*u
            draw.append(lesson(x,e,(ALPHA*p,score),z.edges))
        targets.append(goals)
        noise.append(eps)
        sim.append(draw)
    return World(streams,targets,noise,sim)


def teach(world,teacher,menu,mode):
    if mode=="sim":
        return world.simulated,[]
    if mode not in MODES:
        raise ValueError("unknown teacher")
    runs = [a.run(teacher,menu,s) for s in world.streams]
    batches = []
    for k,stream in enumerate(world.streams):
        data = []
        for i,z in enumerate(stream):
            w = runs[k].before[i]
            target = None
            if mode=="exact":
                target = guide(z,w,world.target[k][i])
            if mode=="peer":
                target = guide(z,w,c.predict(z.x,runs[1-k].matrix))
            data.append(lesson(t.scoring(z.field,w),world.noise[k][i],target,z.edges))
        batches.append(data)
    return batches, [np.sum(r.counts,axis=0).tolist() for r in runs]


def fit(initial,menu,batches):
    theta = initial.copy()
    m,v = np.zeros_like(theta),np.zeros_like(theta)
    scores = []
    for i,stream in enumerate(batches,1):
        stats = [a.utility(theta,menu,*row) for row in stream]
        scores.append(float(np.mean([s for s,_ in stats])))
        g = np.mean([z for _,z in stats],0)
        m,v = .85*m+.15*g,.95*v+.05*g*g
        theta += .10*(m/(1-.85**i))/(np.sqrt(v/(1-.95**i))+1e-6)
        theta = theta.clip(-3.,3.)
    return theta,scores


def revise(before,menu,data):
    sets,cost = data
    theta,fit_log = fit(before,menu,sets[:-2*VALID])
    tests = [row for stream in sets[-2*VALID:] for row in stream]
    scores = [float(np.mean([a.utility(p,menu,*row,False) for row in tests]))
              for p in (before,theta)]
    keep = bool(scores[1]>scores[0])
    return dict(weights=(theta if keep else before).tolist(),adopt=keep,
                candidate=theta.tolist(),fit=fit_log,validation=scores,cost=cost)


def generation(history,worlds,menus,mode):
    def get(i,arm):
        return np.array(history[i][arm]["weights"]) if history else a.INIT
    source = {"self":get(-1,"self"),"static":a.INIT,"first":get(0,"self"),
              "random":get(-1,"random")}
    table = {}
    cache = {}
    for arm,teacher in source.items():
        kind = "random" if arm=="random" else "model"
        menu = menus[kind]
        code = kind,teacher.tobytes()
        if code not in cache:
            lessons,cost = [],[]
            for world in worlds:
                body,work = teach(world,teacher,menu,mode)
                lessons.extend(body)
                cost.extend(work)
            cache[code] = lessons,cost
        table[arm] = revise(get(-1,arm),menu,cache[code])
        if arm in ("static","first"):
            table["fork_"+arm] = revise(source["self"],menu,cache[code])
    return table


def main():
    start_time = perf_counter()
    data = start(["ASSEMBLER.md"])
    writer = c.Writer()
    tape = [writer.propose(KEY,g) for g in range(STEPS)]
    histories = {m:[] for m in MODES}
    simulator = []
    before = a.INIT
    for g,trace in enumerate(tape):
        worlds = [school((KEY,g,i)) for i in range(WORLDS+VALID)]
        menus = menu(KEY,g,trace)
        for mode,history in histories.items():
            row = generation(history,worlds,menus,mode)
            history.append(row)
            print(g+1,mode,[r["adopt"] for r in row.values()],np.round(row["self"]["validation"],3),
                  round(perf_counter()-start_time,2),flush=True)
        sim = [s for w in worlds for s in w.simulated]
        result = revise(before,menus["model"],(sim,[]))
        simulator.append(result)
        before = np.array(result["weights"])
        del worlds,sim
    data.update(key=KEY,history=histories,simulator=simulator,setup=writer.setup,tape=tape,
                seconds=perf_counter()-start_time)
    with OUT.open("x") as f:
        print(json.dumps(data,separators=(",",":"),allow_nan=False),file=f)


if __name__=="__main__":
    main()
