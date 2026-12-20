"""54K. Does proving a complete path help a frozen neural search? Public only."""
from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from . import shuttle_corridor as cc, shuttle_cover as cv, shuttle_cover_trial as ct
from . import shuttle_forks as f, shuttle_order as so, shuttle_ruler_trial as rt
from . import shuttle_trial as tr, shuttle_table as st
from .shuttle_net import Graph, readout
from .domain import HERE, seed

TRAIN, TEST = 9380, 9381
LEVELS = tuple(range(136, 165, 4))
SIZE = 24
FILES = (*rt.FILES, "shuttle_cover_trial.py", "shuttle_corridor.cpp",
         "shuttle_corridor.py", "shuttle_corridor_trial.py")


def train():
    grid, jobs, _ = f.tasks(TRAIN, 8, 108, 48)
    examples = []
    d = sha256()
    for j, (board, word) in zip(jobs, f.school.fresh(TRAIN, 8, 108, 48), strict=True):
        if board != j.board:
            raise ValueError("practice mismatch")
        known = j.mark(grid, word)
        d.update(known.tobytes())
        examples.append((j.graph, known, None, None))
    vectors, receipt = readout()
    nets = {}
    info = dict(qwen=receipt, digest=d.hexdigest())
    for name, embed in (("deep", vectors), ("raw", None)):
        nets[name], info[name] = rt.deep(examples, embed, seed("corridor-net", TRAIN))
    return nets, info


def narrow(links):
    """Compare intermediate and final closure. Copy the old pair bits for Delete."""
    rows = {}
    info = {}
    for name, limit in (("one", 1), ("path", 128)):
        start = perf_counter()
        pairs = [cc.refine(o, limit=limit) for o in links]
        rows[name] = [o for o, _ in pairs]
        info[name] = dict(seconds=perf_counter()-start, steps=[len(t) for _, t in pairs],
                          changed=[int(t[-1, 3]) for _, t in pairs],
                          work=np.sum([t[-1, :3] for _, t in pairs], 0).tolist())
    rows["delete"] = []
    for old, new in zip(links, rows["path"], strict=True):
        r = old.relation.copy()
        gone = np.setdiff1d(old.keep, new.keep)
        r[gone] = 0
        # Cover reads only the submatrix on the surviving diagonal.
        rows["delete"].append(replace(old, relation=r))
    return rows, info


def panel(h, nets, key=TEST, size=SIZE):
    grid, boards, raw, draws = tr.sample(key, 9, h, size)
    rng = np.random.default_rng(seed("corridor", key, h))
    keys = np.concatenate([raw[:, None], rng.bit_generator.random_raw((size, 3, 16))], 1)
    start = perf_counter()
    tabs = [st.prepare(st.compile_task(grid, board), 3) for board in boards]
    prep = perf_counter()-start
    proofs, costs = {}, {}
    for name, prove in (("links", so.prove), ("both", cc.rank_axis)):
        start = perf_counter()
        proofs[name] = [prove(t, 9) for t in tabs]
        costs[name] = prep+perf_counter()-start
    more, info = narrow(proofs["links"])
    proofs.update(more)
    for label in more:
        costs[label] = costs["links"]+info["path" if label == "delete" else label]["seconds"]
    for a, b, changed in zip(proofs["path"], proofs["both"], info["path"]["changed"], strict=True):
        if not changed and np.any(a.relation & ~b.relation):
            raise AssertionError("fixed point weaker than boundary and rank checks")
    result, counts = {}, {}
    for label in rng.permutation(list(proofs)).tolist():
        orders = proofs[label]
        tick = perf_counter()
        jobs = [cv.Cover(o) for o in orders]
        charge = costs[label]+perf_counter()-tick
        counts[label] = [len(j.moves) for j in jobs]
        settings = {"skip": ([{} for _ in jobs], charge)}
        tick = perf_counter()
        graphs = [Graph.build(b, j.table, 9)[0] for b, j in zip(boards, jobs, strict=True)]
        neural = charge+perf_counter()-tick
        for name, (model, book) in nets.items():
            tick = perf_counter()
            scores = [dict(score=rt.r.scale(model.score(g, book), 10.)) for g in graphs]
            settings[name] = (scores, neural+perf_counter()-tick)
        for name, (options, seconds) in settings.items():
            for repeats in ((1, 4) if label == "links" else (1,)):
                tag = label+"_"+name+("_four" if repeats == 4 else "")
                result[tag] = ct.grade(grid, boards, keys[:, :repeats], jobs,
                                       [[arg]*repeats for arg in options], seconds)
    print(h, {k: round(100*v["rates"][0], 1) for k, v in result.items()}, flush=True)
    return dict(side=h, draws=draws, arms=result, events=counts, refinement=info,
                proof_s=costs, base_s=prep, order=list(result),
                boards=sha256(bytes(x for s in boards for x in s)).hexdigest())


def sources():
    return {s: sha256((HERE/s).read_bytes()).hexdigest() for s in FILES}


def run():
    out = HERE/f"shuttle-corridor-{TEST}.json"
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    hashes = sources()
    start = perf_counter()
    cc.native()
    st.native()
    cv.native()
    built = perf_counter()
    nets, meta = train()
    frozen = perf_counter()
    print("frozen", meta["deep"]["digest"], meta["raw"]["digest"], flush=True)
    panels = [panel(h, nets) for h in LEVELS]
    pooled = {name: tr.summarize(panels, name) for name in panels[0]["arms"]}
    record = dict(keys=[TRAIN, TEST], sources=hashes, panels=panels, fit=meta,
                  build_s=built-start, train_s=frozen-built, exam_s=perf_counter()-frozen,
                  size=SIZE, pooled=pooled)
    if hashes != sources():
        raise RuntimeError("changed source")
    with out.open("x") as fp:
        print(json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")), file=fp)
    for name, row in sorted(pooled.items()):
        print(name, np.round(row["rates"], 4), row["star"], round(row["test_s"]+row["walk_s"], 2))


if __name__ == "__main__":
    run()
