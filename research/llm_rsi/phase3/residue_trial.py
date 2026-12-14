"""Public strong-feedback test of self-generated curricula from certified deletions."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from . import deletion_trial as bench, residue as r, suffix as p, xor as x
from .domain import seed, HERE

TRAIN, TEST = 9218, 9219
OUT = HERE / f"residue-{TEST}.json"
FILES = ("RESIDUE.md", "residue.py", "residue_trial.py", *bench.FILES)


class Meter:
    def __init__(self, policy):
        self.policy = policy
        self.actions = 0

    def scores(self, c):
        self.actions += len(c)
        return self.policy.scores(c)


def lessons(key, a, proof):
    b, n = a.shape
    h = proof.shape[1]
    depth, s, f = x.inspect(a, True)
    visible = r.d.frontier(n, proof) >= 0
    if (depth != h).any() or (visible & (s!=1)).any() or not visible.any(1).all():
        raise ArithmeticError("invalid menu")
    valid = s == 1
    size = valid.sum(1)
    start = np.cumsum(size) - size
    rng = np.random.default_rng(seed(key, "sample"))
    offset = rng.integers(size[:,None], size=(b, 8)) + start[:,None]
    choice = np.nonzero(valid)[1][offset]
    selected = np.zeros_like(visible)
    rows = np.arange(b)[:,None]
    selected[rows,choice] = True
    i,j = np.nonzero(selected & ~visible)
    marks = visible.copy()
    nodes = 0
    if len(i):
        marks[i,j], nodes = bench.truth(a, h, i, j, key)
    y = marks[rows,choice].ravel()
    info = dict(labels=len(y), positive=int(y.sum()), unique=int(selected.sum()),
                queries=len(i), new=int(marks[i,j].sum()), nodes=nodes,
                menu=int(size.sum()), exposed=int(visible.sum()))
    return f[rows,choice].reshape(len(y), -1), y, info


def replace(actor, g):
    t0 = perf_counter()
    key = (TRAIN, g)
    teacher = Meter(actor)
    a, word = r.draw(key, 10, 46, 768, 18, teacher)
    z, y, info = lessons(key, a, word)
    model = p.fit(TRAIN, z, y, p.bank())
    info.update(teacher_actions=teacher.actions, seconds=perf_counter()-t0)
    trial = p.play(a, 28, p.Agent(p.demo()), (key,"diagnose"))
    info["demo_solved"] = p.verify(a, trial)
    return p.Agent(p.demo(), model, 3), info


def train():
    actor = dict(g0=p.Agent(p.demo()), sharp=p.Agent(2*p.demo()))
    history = {}

    def make(name, teacher, g):
        actor[name], history[name] = replace(teacher, g)
        s = history[name]
        print(name, s["demo_solved"], s["nodes"], round(s["seconds"], 2), flush=True)

    for i in range(1, 7):
        make(f"g{i}", actor[f"g{i-1}"], i)
        if i>1:
            make(f"fixed{i}", actor["g0"], i)
    for name, source in (("first","g1"), ("lag","g4"), ("double","sharp")):
        make(name, actor[source], 6)
    make("uniform", p.Agent(x.rule()), 6)
    return actor, history


def screen(arms):
    controls = ("g0", "sharp", "fixed6", "first", "lag", "uniform", "double")
    k = [arms[f"g{j}"]["mean"][0] for j in range(7)]
    records = [j for j in range(1,7) if k[j] >= .005 + max(k[:j])]
    final = arms["g6"]
    delta = np.array(final["mean"]) - np.max([arms[m]["mean"] for m in controls], axis=0)
    tests = dict(growth=len(records)>=3 and max(records)>3,
                 margin=bool(np.all(delta>=[.02,.02,0])),
                 frontier=any(v>max(arms[m]["stars"][n] for m in controls)
                              for n,v in final["stars"].items()),
                 exact=all(not c["replay_gap"] for a in arms.values() for c in a["cells"]))
    return dict(records=records, comparisons=controls, delta=delta.tolist(),
                checks=tests, passed=all(tests.values()))


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    actors, history = train()
    arms = {}
    for name, actor in actors.items():
        results = [bench.score(actor,n,h,48,TEST) for n,h in bench.LADDER]
        arms[name] = bench.summary(results)
        print(name, np.round(arms[name]["mean"],4), arms[name]["stars"], flush=True)
    decision = screen(arms)
    print(decision, flush=True)
    payload = dict(keys=[TRAIN,TEST], history=history, arms=arms, decision=decision,
                   elapsed=perf_counter()-start,
                   hashes={f:sha256((HERE/f).read_bytes()).hexdigest() for f in FILES})
    with OUT.open("x") as out:
        print(json.dumps(payload, separators=(",", ":"), allow_nan=False), file=out)


if __name__ == "__main__":
    run()
