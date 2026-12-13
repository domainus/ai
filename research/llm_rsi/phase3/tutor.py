"""Public label intervention. The teacher cannot alter the labels after seeing the test."""
from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch as T

from . import consensus as c, split_fit as f, split_graph as s, split_judge as v
from . import twins as t, twins_learn as learn
from .domain import HERE, seed

KEY = 8341
OUT = HERE/f"tutor-{KEY}.json"
QUERIES = 16
ARCHIVE = ("G0","G1","G3","G6","First6")
ARMS = ("Matrix","True",*ARCHIVE,"Sep0","Sep6","Source","Live","First","Independent")


@dataclass(frozen=True)
class Tests:
    source: np.ndarray
    references: np.ndarray
    targets: np.ndarray
    graph: np.ndarray
    word: np.ndarray
    right: np.ndarray


def make_tests(key,ideal,queries=QUERIES):
    rng = np.random.default_rng(seed("lesson-links",key))
    def features(*dims):
        return rng.standard_normal(dims,dtype=np.float32)
    n = len(ideal)*queries
    x = t.direction(features(len(ideal),queries,t.D))
    y = learn.predict(x,ideal.numpy()).reshape(n,1,t.D,1)
    refs = features(n,c.N,c.M,t.D)
    answer = features(n,c.K,c.M,t.D)
    right = (refs@y)[...,0].argmax(-1)
    word = (answer@y)[...,0].argmax(-1)
    graph = rng.random((n,c.K,c.M,c.N,c.M),dtype=np.float32)<c.P
    i,j,k = np.ogrid[:n,:c.K,:c.N]
    graph[i,j,word[:,:,None],k,right[:,None,:]] = True
    return Tests(x,refs,answer,graph,word,right)


def designate(x,refs,teacher):
    w = x if teacher is None else learn.predict(x,teacher.numpy())
    return (refs@w.reshape(-1,1,t.D,1))[...,0].argmax(-1)


def reveal(graph,guess):
    return np.take_along_axis(graph,guess[:,None,None,:,None],axis=-1)[...,0]


def recover(bits,method):
    if method=="separate":
        return bits.sum(-1).argmax(-1)
    if method!="joint":
        raise ValueError("unknown decoder")
    chosen = c.block_counts(bits).reshape(len(bits),-1).argmax(1)
    return np.stack(np.unravel_index(chosen,(c.M,)*c.K),1)


def teaching(x,targets,word):
    total = (targets[np.arange(len(word))[:,None],np.arange(c.K),word]
             -targets.mean(2)).sum(1)
    return T.from_numpy(x.swapaxes(-1,-2)@total.reshape(x.shape))


def instruction(tests,teacher,method):
    proposed = designate(tests.source,tests.references,teacher)
    word = recover(reveal(tests.graph,proposed),method)
    same = word==tests.word
    return teaching(tests.source,tests.targets,word),[
        int((proposed==tests.right).sum()),int(same.sum()),int(same.all(1).sum())]


def archive(book):
    a = {"G0":s.initial()}
    for name in ARCHIVE[1:]:
        g = int(name[-1])
        tag = "first" if name=="First6" else "self"
        a[name] = T.tensor(book["history"]["blind"][g-1][tag]["theta"],dtype=T.float32)
    return a


def revise(student,teacher,name,drills):
    data,statistics = [],[]
    for drill,tests in drills:
        if name=="Matrix":
            goal = drill.ideal
        elif name=="True":
            goal = teaching(tests.source,tests.targets,tests.word)
        else:
            matrix = None if teacher is None else s.program(drill.lesson,teacher)
            method = "separate" if name in ("Sep0","Sep6","Independent") else "joint"
            goal,stats = instruction(tests,matrix,method)
            statistics.append(stats)
        data.append(v.Data(drill.lesson,None,None,goal))
    updated,trace = f.advance(student,data,None,name,"direct")
    return updated,dict(**updated.summary(),trace=trace,stats=statistics)


def step(g,states,fixed,drills):
    row = {}
    current = states["Live"]
    fixed = dict(fixed,Sep0=fixed["G0"],Sep6=fixed["G6"],Source=None)
    teachers = dict(fixed,First=states["early"].theta,Live=states["Live"].theta,
                    Independent=states["Independent"].theta,Fork0=fixed["G0"],
                    Fork1=states["early"].theta)
    for name in ARMS+(("Fork0","Fork1") if g else ()):
        start = perf_counter()
        pupil = current if name.startswith("Fork") else states[name]
        updated,values = revise(pupil,teachers.get(name),name,drills)
        row[name] = dict(**values,seconds=perf_counter()-start)
        if not name.startswith("Fork"):
            states[name] = updated
    if not g:
        states["early"] = states["Live"]
    return row


def train():
    start = perf_counter()
    raw = f.OUT.read_bytes()
    fixed = archive(json.loads(raw))
    states = dict.fromkeys((*ARMS,"early"),f.Edit(s.initial()))
    history,setup = [],[]
    for g in range(v.STEPS):
        tick = perf_counter()
        drills = []
        for i in range(v.FIT):
            key = KEY,g,i
            batch = v.school(key,t.P)
            drills.append((batch,make_tests(key,batch.ideal)))
        setup.append(perf_counter()-tick)
        row = step(g,states,fixed,drills)
        history.append(row)
        print(g+1,round(perf_counter()-start,2),
              [(k,sum(x[1] for x in row[k]["stats"])) for k in ("G0","G6","Live","First")],
              flush=True)
    return dict(key=KEY,archive=sha256(raw).hexdigest(),history=history,setup=setup,
                seconds=perf_counter()-start)


if __name__=="__main__":
    result = train()
    with OUT.open("x") as dst:
        print(json.dumps(result,separators=(",",":"),allow_nan=False),file=dst)
