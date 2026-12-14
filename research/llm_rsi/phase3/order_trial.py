"""9352–54. Can a better continuation generate better order lessons?"""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from . import dock, factor_lora as lora, gap, order as o, order_model as om, order_teach as t
from . import pallet_check as pc, pallet_search as ps, warehouse
from .domain import HERE

LEVELS = ((14,36), (16,42), (18,48), (20,56), (22,64))
SIZE = 64
TRIES = 16
COLD = ("uniform","advance","prior","early","linear")
START = 9352


def direct(panel, key, jobs, checked, name):
    start = perf_counter()
    if name == "fresh":
        run = dock.run(panel.raw, key, gap.AIR, tries=TRIES*t.DEPTH, trace=False)
        wins, words = run.win, run.words
        hits = wins.reshape(len(jobs),TRIES,t.DEPTH).any(-1)
        nodes = int(run.stats[...,0].sum())
    else:
        cap = jobs[0].length
        stats, words = ps.search(jobs, key, name, TRIES, cap)
        if np.any(stats[...,0] == 0):
            raise ArithmeticError("failed search")
        wins = hits = stats[...,0] == 1
        nodes = int(stats[...,1].sum())
    elapsed = perf_counter()-start
    for i, j in zip(*np.where(wins)):
        word = words[i,j,:jobs[i].length].tobytes()
        if word not in checked[i]:
            jobs[i].prefix(word)
            checked[i].add(word)
    return hits, dict(seconds=elapsed, solved=int(wins.sum()), requests=int(wins.size),
                      proof=sha256(words[wins].tobytes()).hexdigest(), nodes=nodes)


def deploy(systems, key, strong):
    reports = []
    for n, h in LEVELS:
        test = key, n
        panel = o.mistakes(test, SIZE, n, h, 5, h*2//5)
        jobs = warehouse.unpack(panel.raw)
        checked = [set() for _ in jobs]
        row = dict(panel=t.info(panel), size=[n,h])
        for name, rule in systems.items():
            if rule is None:
                hits, audit = direct(panel, test, jobs, checked, name)
            else:
                start = perf_counter()
                run = o.run(panel, test, rule, strong=strong, tries=TRIES, depth=t.DEPTH)
                elapsed = perf_counter()-start
                run.verify(jobs, checked)
                hits, audit = run.hits, dict(seconds=elapsed, **t.record(run))
            row[name] = {**pc.rates(hits), "bits":np.packbits(hits).tobytes().hex(), **audit}
        row["unique"] = sum(map(len,checked))
        reports.append(row)
        print("rung", n, *(row[a]["solved"] for a in ("g0","g6","uniform","starter","prior_fixed")))
    return reports


def score(rows):
    out = {}
    for name in rows[0]:
        if name in ("size","panel","unique"):
            continue
        rates = np.array([r[name]["rates"] for r in rows])
        out[name] = dict(pass_k=rates.mean(0).tolist(),
                         star=np.max(np.where(rates>=.5, np.array(LEVELS)[:,:1], 0),axis=0).tolist(),
                         wall=sum(r[name]["seconds"] for r in rows))
    return out


def gate(stats, prefix):
    snapshots = [stats[prefix+"g"+str(k)] for k in range(t.ROUNDS+1)]
    controls = [snapshots[0]]+[stats[prefix+x] for x in COLD]+[stats[x] for x in
                ("starter","advance_fixed","prior_fixed","raw","fresh")]
    record = 0
    high = snapshots[0]["pass_k"][0]
    late = False
    for i, v in enumerate(snapshots[1:],1):
        if v["pass_k"][0] >= high+.005:
            record += 1
            late |= i >= 5
        high = max(high,v["pass_k"][0])
    other = np.max([z["pass_k"] for z in controls],axis=0)
    delta = snapshots[-1]["pass_k"]-other
    return dict(growth=record>=3 and late, records=record,
                margin=bool(np.all(delta>=[.02,.01,0.])), delta=delta.tolist(),
                star=snapshots[-1]["star"][0]>max(r["star"][0] for r in controls),
                freeze=bool(snapshots[-1]["pass_k"][0]>stats[prefix+"early"]["pass_k"][0]+.01))


def certify(run):
    for room in run["source"]+[run["reset"]]:
        assert len({v["questions"] for k,v in room.items() if k!="panel"}) == 1
        for name, v in room.items():
            if name=="panel":
                continue
            c = np.frombuffer(bytes.fromhex(v["costs"]),np.uint8)
            assert np.array_equal(np.bincount(c,minlength=t.DEPTH+2),v["lengths"])
            assert int((c>=2).sum())==v["solved"]
            assert len(bytes.fromhex(v["pairs"]))==v["lessons"]*4
    for row in run["transfer"]:
        for name in run["stats"]:
            v = row[name]
            bits = np.unpackbits(np.frombuffer(bytes.fromhex(v["bits"]),np.uint8)).reshape(SIZE,TRIES)
            rates = pc.rates(bits.astype(bool))
            assert v["rates"]==rates["rates"] and v["hist"]==rates["hist"]
    assert score(run["transfer"])==run["stats"]
    assert run["gates"]=={p: gate(run["stats"],p) for p in ("","src_")}


def main(start=START,strong=True):
    if not __debug__:
        raise RuntimeError("enable checks")
    torch.set_num_threads(1)
    ps.native(),o.native(),gap.native(),dock.native(),warehouse.native()
    clock = perf_counter()
    head = lora.Head(om.CACHE, contexts=om.CONTEXT)
    teachers, source = t.evolve(head, start, strong)
    pupils, reset = t.handoff(head, start+1, teachers, strong)
    systems = {**pupils, **{"src_"+a:v for a,v in teachers.items()},
               "starter":o.ZERO, "raw":head.base.numpy(), "advance_fixed":t.FIXED["advance"],
               "prior_fixed":t.FIXED["prior"], "fresh":None,"wind":None,"full":None}
    transfer = deploy(systems,start+2,strong)
    stats = score(transfer)
    gates = {p:gate(stats,p) for p in ("","src_")}
    files = ("domain.py", "pallet.py", "pallet.cpp", "pallet_search.py", "pallet_check.py",
             "warehouse.py", "warehouse.cpp", "dock.cpp", "dock.py", "gap.py", "gap.cpp",
             "order.cpp", "order.py", "order_model.py", "order_teach.py", "order_trial.py",
             "factor_model.py", "factor_lora.py")
    out = dict(key=start, strong=strong, model=head.meta, source=source, reset=reset,
               policies={a:v.astype("<f8").tobytes().hex() for a,v in systems.items() if v is not None},
               transfer=transfer, stats=stats, gates=gates, seconds=perf_counter()-clock,
               sources={f: sha256((HERE/f).read_bytes()).hexdigest() for f in files})
    certify(out)
    print(json.dumps(gates))
    with (HERE/f"order-{start+2}.json").open("x") as f:
        print(json.dumps(out, separators=(",", ":"), allow_nan=False),file=f)


if __name__ == "__main__":
    main()
