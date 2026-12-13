"""Diagnostic for the value of switching inside a proof. No learning on transfer."""
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from . import cases as c, teaching as t
from .domain import HERE, seed
from .pilot import digest, measure

BANK = (t.ROOT, t.EXPERT)


@lru_cache(1)
def planner():
    with tempfile.TemporaryDirectory() as folder:
        obj = Path(folder)/"prefix.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(HERE/"prefix.cpp"), "-o", str(obj)], check=True)
        lib = ct.CDLL(str(obj))
        i, p = ct.c_int, ct.POINTER(ct.c_int)
        lib.prefix.argtypes = [i, i, p, p, p, i, ct.c_uint64, i, i, p, ct.POINTER(ct.c_int64)]
        lib.prefix.restype = i
        return lib.prefix


def best(problem, menu, bank, depth, cap, key):
    for w in bank:
        args = problem.pack(menu, w, cap, key)
    if not bank or depth not in range(4):
        raise ValueError("prefix parameters")
    values = c.vector([x for w in bank for x in w])
    path, work = (ct.c_int*cap)(), ct.c_int64()
    cost = planner()(*args[:4], values, cap, key, len(bank), depth, path, ct.byref(work))
    if cost < 0:
        raise ValueError("bad input")
    return (tuple(path[:cost]) if cost <= cap else None), work.value


def refit(history, reg, source):
    reset = history["resets"][reg]
    index = list(reset["students"]).index("self.6")
    return t.fit([(z["x"], z["costs"][index if (j % len(t.RUNGS) >= 3) == source else 0])
                  for j, z in enumerate(reset["examples"])])


def menus(history):
    return {reg+"."+side: refit(history, reg, side == "hard")
            for reg in t.REGIMES for side in ("easy", "hard")}


def diagnostic(task):
    g, menu, root, variants, baseline = task
    p, trials, checks = c.Problem(g), {}, set()
    digest_ = sha256()
    for j in range(16):
        key = seed(root, j)

        def enter(name, proof, cap, work):
            if proof is not None and proof not in checks:
                c.verify(g, proof, cap)
                checks.add(proof)
            digest_.update(repr(proof).encode())
            trials.setdefault(name, []).append((int(proof is not None), work))

        for k, policy in variants.items():
            proof = p.solve(menu, policy, t.BUDGET, key)
            enter(k, proof, t.BUDGET, len(proof) if proof is not None else t.BUDGET)
        proof = p.solve(menu, t.EXPERT, 48, key)
        enter("expert48", proof, 48, len(proof) if proof is not None else 48)
        cost = len(proof) if proof is not None else 49
        trials.setdefault("expert33", []).append((int(cost <= 33), 0))
        if (cost <= 24) != baseline["heuristic"][j]:
            raise ValueError("different stream")
        won = baseline["G0"][j] or cost <= 24
        trials.setdefault("depth0", []).append((int(won), 0))
        for depth in (1, 2):
            name = f"depth{depth}"
            if won:
                trials.setdefault(name, []).append((1, 0))
            else:
                z, work = best(p, menu, BANK, depth, t.BUDGET, key)
                enter(name, z, t.BUDGET, work)
                won = z is not None
    return trials, len(checks), digest_.hexdigest()


def run(previous, out):
    tic = perf_counter()
    r = json.loads(previous.read_bytes())
    root = seed("branch-monitor", r["seed"])
    h = r["histories"]
    assert digest(h) == r["freeze"]
    menu = t.roster(h["traces"][-1])
    variants = menus(h)
    with ProcessPoolExecutor(8) as pool:
        graphs = t.panel(root, t.WORLDS, True, pool)
        assert digest(graphs) == r["monitor"]["graphs"]
        base = {n: np.frombuffer(bytes.fromhex(r["monitor"]["results"][n]["paths"]),
                                  dtype=np.uint8).reshape(-1, 16) > 0 for n in ("G0", "heuristic")}
        tasks = [(g, menu, seed(root, i), variants, {n: hit[i] for n, hit in base.items()})
                 for i, g in enumerate(graphs)]
        records = []
        for item in pool.map(diagnostic, tasks):
            records.append(item)
            if len(records) % 14 == 0:
                print("Diagnostics", len(records), flush=True)
    tables = {}
    for name in records[0][0]:
        events = np.array([x[0][name] for x in records])
        hits = events[:, :, 0].sum(1)
        m = measure(hits, t.RUNGS)
        tables[name] = dict(hits=hits.tolist(), events=bytes(events[:, :, 0].astype("uint8")).hex(),
                            work=int(events[:, :, 1].sum()), passes=m)
        print(name, int(hits.sum()), [round(v["mean"], 5) for v in m.values()], m["1"]["d"],
              tables[name]["work"])
    report = dict(seed=r["seed"], source=sha256(previous.read_bytes()).hexdigest(),
                  variants=variants, records=[z[1:] for z in records], summary=tables,
                  seconds=perf_counter()-tic)
    with out.open("x") as f:
        json.dump(report, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    run(HERE/"continuations-6301.json", HERE/"prefix-6301.json")
