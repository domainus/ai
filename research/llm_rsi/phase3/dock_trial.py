"""9343–45. Public, one seed. Rebuild all solvers before the larger jobs."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from . import dock as d, dock_model as dm, dock_train as t, factor_lora as lm
from . import pallet_search as ps, warehouse as wh
from .domain import HERE, seed
from .pallet_check import rates, TRIES

FIT, RESET, TEST = 9343, 9344, 9345
DEPTHS = (14, 16, 18, 20, 22)
PANEL = 96
FIXED = ("air", "wind", "full")


def measure(tasks, raw, n, name, weights, checked):
    key = seed(TEST, "attempt", n)
    start = perf_counter()
    if weights is None:
        stats, words = ps.search(tasks, key, name, TRIES, 3*n if n <= 20 else 64)
        if (stats[..., 0] == 0).any():
            raise ArithmeticError("false refutation")
        hit = stats[..., 0] == 1
        size, cost = stats[..., 1], stats[..., 2]
    else:
        w = np.tile(weights, (len(raw)//len(weights),1))
        out = d.run(raw, key, w, tries=TRIES, trace=False)
        hit, words = out.win, out.words
        size, cost = out.stats[..., 0], out.stats[..., 1]
    elapsed = perf_counter()-start
    replay = 0
    digest = sha256()
    for i,j in zip(*np.where(hit)):
        word = words[i,j,:tasks[i].length].tobytes()
        digest.update(word)
        if word not in checked[i]:
            tasks[i].prefix(word)
            checked[i].add(word)
            replay += 1
    return dict(**rates(hit), hit_bits=np.packbits(hit).tobytes().hex(),
                seconds=elapsed, replays=replay, actions=int(size.sum()), candidates=int(cost.sum()),
                words=digest.hexdigest())


def ladder(models):
    out = {}
    for n in DEPTHS:
        h = min(n*3, 64)
        raw, order, tries = wh.generate(TEST, PANEL, n, h, 5, 2*h//5)
        tasks = wh.unpack(raw)
        for job, known in zip(tasks, order):
            job.prefix(known)
        panel = dict(sha256=sha256(raw.tobytes()).hexdigest(), draws=int(tries.sum()),
                     active=sum(len(set(w)) for w in order))
        checked = [set() for _ in tasks]
        for name in FIXED:
            panel[name] = measure(tasks, raw, n, name, None, checked)
        for mode, arms in models.items():
            panel[mode] = {a:measure(tasks, raw, n, a, w, checked) for a,w in arms.items()}
            print(n, mode, *(round(r["rates"][0], 3) for r in panel[mode].values()))
        out[str(n)] = panel
    return out


def screen(out, mode):
    names = list(next(iter(out.values()))[mode]) + list(FIXED)
    def scores(a):
        mat = np.array([(v if a in FIXED else v[mode])[a]["rates"] for v in out.values()])
        return dict(mean=mat.mean(0).tolist(), star=[max([int(n) for n,x in zip(out,col)
                                                         if x >= .5], default=0) for col in mat.T])
    rows = {a:scores(a) for a in names}
    rival = [rows[a] for a in names if a not in {f"g{i}" for i in range(1,7)}]
    z = np.array([rows[f"g{i}"]["mean"] for i in range(7)])
    records = np.diff(np.maximum.accumulate(z[:, 0]))
    best = np.max([r["mean"] for r in rival], axis=0)
    gates = dict(growth=(records >= .005).sum() >= 3 and records[-2:].max() >= .005,
                 win=np.all((z[-1]-best) >= [.02, .01, 0.]),
                 frontier=rows["g6"]["star"][0] > max(r["star"][0] for r in rival),
                 swap=z[-1,0] > rows["early"]["mean"][0]+.01)
    return dict(scores=rows, gates={k:bool(v) for k,v in gates.items()})


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ps.native()
    d.native()
    wh.native()
    begin = perf_counter()
    head = lm.Head(dm.CACHE, contexts=dm.CONTEXT)
    record = dict(keys=[FIT, RESET, TEST], panel=PANEL, tries=TRIES, model=head.meta)
    models = {}
    for mode in ("strong","blind"):
        strong = mode == "strong"
        choices, log = t.train(head, FIT, strong)
        students, reset = t.pupils(RESET, strong, choices)
        models[mode] = students
        record[mode] = dict(history=log, reset=reset,
                            writers={k:np.round(p.numpy(),7).tolist() for k,p in choices.items()},
                            pupils={k:np.round(w,7).tolist() for k,w in students.items()})
    record["ladder"] = ladder(models)
    record["screen"] = {k:screen(record["ladder"], k) for k in models}
    record["seconds"] = perf_counter()-begin
    record["sources"] = {x:sha256((HERE/x).read_bytes()).hexdigest() for x in
                         ("domain.py","pallet.cpp","pallet.py","pallet_search.py","pallet_check.py",
                          "warehouse.cpp","warehouse.py","dock.cpp","dock.py","dock_model.py",
                          "factor_lora.py","dock_train.py","dock_trial.py","DOCK.md")}
    with (HERE/f"dock-{TEST}.json").open("x") as f:
        print(json.dumps(record, allow_nan=False, separators=(",",":")), file=f)
    for mode,v in record["screen"].items():
        print(mode, v["gates"])


if __name__ == "__main__":
    main()
