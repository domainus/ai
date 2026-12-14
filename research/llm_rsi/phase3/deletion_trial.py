"""Public single-seed measurement of what a perfect completion checker could teach."""

import json
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch

from . import deletion as d, fence, suffix as p, xor as x
from .domain import HERE, seed

TRAIN = 9211
TEST = 9212
SCHOOLS = ((8, 26), (9, 30), (10, 32))
LADDER = ((12, 48), (12, 54), (12, 60), (12, 66), (16, 80), (16, 96))
OUT = HERE / f"deletion-{TEST}.json"
FILES = ("DELETION.md", "deletion_trial.py", "deletion.py", "suffix.py", "xor.py",
         "xor.cpp", "fence.py", "fence.cpp", "radius-reset-9183.json",
         "radius-menu-9181.json", "radius_menu.py", "radius.py", "domain.py")


def truth(a, h, i, j, key):
    child = a[i]
    x.step(child, j)
    keys = np.random.default_rng(seed(key, "branch")).bit_generator.random_raw(len(i))
    work, pending = 0, np.arange(len(i))
    live = np.zeros(len(i), bool)
    for cap in (16384, 1_000_000, 10_000_000):
        roll = fence.prove(child[pending], h-1, cap, keys=keys[pending], w=p.demo(),
                           cache=min(cap, 2**18))
        work += int(roll.visits.sum())
        hit = roll.status > 0
        live[pending] = hit
        p.verify(a, p.Trials(hit, roll.paths, 0, 0), j[pending], i[pending])
        pending = pending[roll.status == 0]
        if not len(pending):
            return live, work
    raise ArithmeticError("unresolved branches")


def school(n, h, size):
    a, path = x.tight(TRAIN, n, h, size, True)
    p.verify(a, p.Trials(np.ones(size, bool), path, 0, 0))
    _, s, f = x.inspect(a, True)
    i, j = np.nonzero(s == 1)
    known = d.frontier(n, path) >= 0
    if np.any(known & (s != 1)):
        raise ArithmeticError("exposure without a drop")
    live, work = truth(a, h, i, j, (TRAIN, n))
    labels = {"first": path[i, 0] == j, "proof": known[i, j], "all": live}
    union = known.copy()
    hit = np.zeros(size, int)
    attempts = []
    for trial in range(4):
        draw = p.play(a, h, p.Agent(p.demo()), (TRAIN, n, trial))
        ok = draw.hit
        solved = p.verify(a, draw)
        extra = d.frontier(n, draw.moves[ok]) >= 0
        if np.any(extra & (s[ok] != 1)):
            raise ArithmeticError("discovered illegal action")
        before = union.sum()
        hit += ok
        union[ok] |= extra
        attempts.append([solved, draw.states, draw.actions, int(union.sum()-before)])
        if trial == 0:
            labels["one"] = union[i, j].copy()
    labels["four"] = union[i, j]
    if not (np.stack(list(labels.values())) <= live).all():
        raise ArithmeticError("false lesson")
    stats = dict(n=n, h=h, size=size, moves=len(i), nodes=work, attempts=attempts,
                 any_proof=int((hit>0).sum()), positive={k:int(v.sum()) for k,v in labels.items()})
    print("school", stats, flush=True)
    return f[i, j], labels, stats


def score(actor, n, h, b, key=TEST):
    a = x.tight(key, n, h, b)
    start = perf_counter()
    rows = np.repeat(a, 16, axis=0)
    t = p.play(rows, h, actor, (key, n, h))
    sec = perf_counter() - start
    good = p.verify(rows, t)
    hit = t.hit.reshape(b, 16)
    return dict(n=n, h=h, tasks=b, histogram=np.bincount(hit.sum(1), minlength=17).tolist(),
                pass_k=x.rates(hit).tolist(), valid=good, states=t.states, actions=t.actions,
                solver_seconds=sec, replay_gap=0)


def summary(cells):
    return dict(mean=np.mean([v["pass_k"] for v in cells], axis=0).tolist(),
                stars={str(n):max([0]+[v["h"] for v in cells if v["n"] == n and v["pass_k"][0] >= .5])
                       for n in {v["n"] for v in cells}}, cells=cells)


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    bank = p.bank()
    dataset = [school(n, h, 768) for n, h in SCHOOLS]
    z = np.vstack([v[0] for v in dataset])
    print("training menu ready", round(perf_counter()-start, 2), flush=True)
    arms = {}
    for name in ("demo", "first", "proof", "one", "four", "all", "raw"):
        begin = perf_counter()
        if name == "demo":
            a = p.Agent(p.demo())
        else:
            bits = np.hstack([v[1]["all" if name == "raw" else name] for v in dataset])
            model = p.fit(TRAIN, z, bits, None if name == "raw" else bank)
            a = p.Agent(p.demo(), model, 4)
        elapsed = perf_counter()-begin
        cells = [score(a, n, h, 64) for n, h in LADDER]
        arms[name] = dict(**summary(cells), fit_seconds=elapsed)
        print(name, np.round(arms[name]["mean"], 4), arms[name]["stars"],
              round(perf_counter()-start, 1), flush=True)
    gap = np.subtract(arms["all"]["mean"], arms["proof"]["mean"])
    report = dict(train=TRAIN, test=TEST, schools=[v[2] for v in dataset], arms=arms,
                  delta=gap.tolist(), large=bool(gap[0] >= .02 and gap[1] >= .01),
                  elapsed=perf_counter()-start, hashes={f:sha256((HERE/f).read_bytes()).hexdigest()
                                                      for f in FILES})
    with OUT.open("x") as file:
        print(json.dumps(report, separators=(",", ":"), allow_nan=False), file=file)


if __name__ == "__main__":
    run()
