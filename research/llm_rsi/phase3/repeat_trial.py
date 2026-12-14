"""Public 38B diagnostic of the frozen 38A trajectories. No new source fit."""

import json
from time import perf_counter

import numpy as np

from . import carry_trial as q, repeat_signal as f
from .carry_check import verify_row

r, t = q.r, q.t
SIGNAL, RESET, DEPLOY = 9133, 9134, 9135
BATCHES = 32
ACTIVE = ("raw","inflate","shrink","diag","perp","copy","source","shuffle","log","fast","reuse","u0","signed","minus","u_log","u_two","aligned","misaligned")


def base(mode):
    return q.HERE/f"repeat-{mode}-{SIGNAL}.json"


def replay(vectors, mode):
    """Materialize only the two needed paths, checking every intermediate hash."""
    archive = q.HERE/f"carry-{mode}-{t.FIT}.json"
    receipt = json.loads(archive.read_bytes())
    eps = t.MODES[mode]
    training, bits = t.practice(t.FIT, range(4), 6, eps)
    assert bits==receipt["train"]["bits"] and q.code()==receipt["code"]
    paths = {}
    for arm in ("live", "log"):
        path, _, state = t.walk(vectors, training, arm)
        assert state["states"]==receipt["train"]["trace"][arm]["states"]
        paths[arm] = path
    return paths, q.enc.digest(archive)


def fresh(vectors, pair, log, name):
    """A common zero-start recipient. The step size bounds path length, not displacement."""
    l = np.zeros_like(log)
    if name == "copy":
        return r.weight(2*t.ETA*r.unit(log))
    if name == "reuse":
        return r.weight(log)
    memory = 0.
    for cards, obs in pair:
        p = r.weight(l)
        if name=="shuffle":
            obs = np.roll(obs, 1, axis=0)
        g = r.sym(r.gradient(p, vectors, (cards,obs)))
        memory = .75*memory+r.unit(g)
        h = r.axis(memory)
        if name in ("u0","signed","minus","u_log","u_two"):
            step = f.transport(l, log, h)
        elif name in ("aligned","misaligned"):
            step = f.transport(l, log, r.axis(memory - p*((memory*p).sum()/len(p))))
        elif name in ("raw","fast"):
            step = h
        elif name=="inflate":
            step = r.direction(log, h)
        else:
            weights = {"diag":(1,1,0), "perp":(0,.65,.04)}.get(name, f.GAINS)
            step = f.filter_gradient(log, h, weights)
        l += (8. if name=="fast" else t.ETA)*step
    return r.weight(l)


def train(vectors, mode, paths):
    eps = t.MODES[mode]
    replicas, bits = t.practice(SIGNAL,[5,6],BATCHES,eps)
    moments = np.stack([r.axis(r.gradient(np.eye(vectors.shape[1]),vectors,row)) for row in replicas])
    diag = [f.inspect(l,moments) for l in paths["live"][1:]]
    arms = {name:paths["live"][-1] for name in ACTIVE}
    arms.update(log=paths["log"][-1], u_log=paths["log"][-1], u_two=paths["live"][2],
                minus=-paths["live"][-1], misaligned=-paths["live"][-1], u0=np.zeros_like(paths["live"][-1]))
    arms.update({f"g{i}": log for i, log in enumerate(paths["live"][1:-1],1)})
    weights = {name:[] for name in arms}
    replies = []
    for j in range(4):
        pair, b = t.practice((RESET,j),[5,6],2,eps)
        other, x = t.practice((RESET,j),range(4),2,eps)
        for name, log in arms.items():
            data = other if name=="source" else pair
            weights[name].append(fresh(vectors, data, log, name))
        replies.append([b,x])
    return weights, dict(energy=diag, signal=bits, bits=replies,
                         heads={k:[t.digest(a) for a in p] for k,p in weights.items()})


def deploy(vectors, weights):
    results = {k:[] for k in weights}
    for n in q.RUNGS:
        data, truth = r.school(DEPLOY,[7],n,q.VENDORS)
        pair = r.scores(np.eye(vectors.shape[1]),data,vectors)
        scales = tuple(map(q.d.norm,pair))
        rng = np.random.default_rng(r.task.seed("cross-tries",DEPLOY,n))
        noise = rng.gumbel(scale=.01,size=(2,q.VENDORS,q.SAMPLES,n,n))
        for k, heads in weights.items():
            pair = q.ladder(vectors,heads,data)
            results[k].append(q.outcomes(pair,truth,scales,noise,False))
    return {k:q.summarize(rows) for k,rows in results.items()}


def forecast(rows, diag):
    m = diag[-1]
    first = lambda k: rows[k]["hit"][0]
    return dict(high_noise=m["total"][2]>.75 and m["fit"][2]<.09,
                old=m["fit"][0]>.90, middle=.35<m["fit"][1]<.90,
                order=m["inflated"]<m["raw"]<m["old"]<m["shrink"],
                polarity=first("signed")>first("minus")+.04,
                improvement=first("signed")>first("u0")+.03,
                near=m["optimum"]-m["shrink"]<.015,
                transfer=first("shrink")-first("raw")>.06,
                alternative=abs(first("shrink")-first("log"))<.03,
                teacher=first("reuse")>first("shrink")+.10)


def contrast(scores):
    refs = {"shrink": ["copy","source","log","diag","fast"],
            "signed": ["u_log","u_two","copy","fast","minus","u0"]}
    def gaps(k, controls):
        wins = np.array(scores[k]["hit"]) - np.max([scores[z]["hit"] for z in controls], axis=0)
        d = scores[k]["d"] - max(scores[z]["d"] for z in controls)
        return dict(diff=wins.tolist(), rungs=d, witness=bool(d>0 and np.all(wins >= [.01,0.,0.])))
    return {k:gaps(k, controls) for k, controls in refs.items()}


def verify(row):
    assert row["contrast"]==contrast(row["scores"])
    assert row["code"]==sources()
    assert row["archive"]==q.enc.digest(q.HERE/f"carry-{row['mode']}-{t.FIT}.json")
    assert row["forecast"]==forecast(row["scores"],row["energy"])
    for k in row["scores"]:
        verify_row(row["scores"][k],False)
    for stats in row["energy"]:
        assert np.isclose(sum(stats["total"]),1.) and np.isclose(sum(stats["signal"]),stats["raw"])
    assert set(row["heads"]) == set(ACTIVE) | {f"g{i}" for i in range(1,6)}


def sources():
    names = ("repeat_signal.py","repeat_trial.py","REPEAT.md","carry_check.py")
    return {**q.code(), **{key:q.enc.digest(q.HERE/key) for key in names}}


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    vectors = q.lesson_rule.load().x.astype(float)
    for mode in t.MODES:
        start=perf_counter()
        paths, archive = replay(vectors,mode)
        weights, log = train(vectors, mode, paths)
        frozen=perf_counter()
        scores = deploy(vectors, weights)
        row = dict(mode=mode, code=sources(), archive=archive, **log, scores=scores, contrast=contrast(scores),
                   forecast=forecast(scores,log["energy"]), seconds=[frozen-start,perf_counter()-frozen])
        verify(row)
        print(mode,row["forecast"],row["seconds"])
        q.write(base(mode),row)


if __name__=="__main__":
    main()
