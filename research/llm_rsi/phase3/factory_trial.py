"""Public screen. Replace only the prices when rebuilding from scratch."""

from hashlib import sha256
import json
from math import comb
from time import perf_counter

import numpy as np

from . import factory as f, factory_share as sh

KEY = 9317
ARMS = ("live", "fixed", "list", "sqrt", "inverse")
JOBS = 64
R = 16
CAPS = (36, 28, 22, 17, 13, 10, 7)
RATE = np.array([[1-comb(R-i, k)/comb(R, k) for k in (1, 4, 16)] for i in range(R+1)])


def reset(a, orders, keys, price):
    # Compile each requested root afresh for each independent attempt.
    w = sh.Work()
    roots = np.tile(a.roots, (R, 1))
    out = w.run(a.plant, roots, keys, price)
    f.replay(a.plant, roots, out)
    banks = out.reshape(R, a.m, -1)
    panels = np.stack([a.link(orders, b) for b in banks])
    cost = (panels-orders) @ a.cost
    hist = (cost[..., None] <= CAPS).sum(0)
    return dict(**w.as_dict(), exact=np.mean([a.value(b) for b in banks]),
                samples=cost.mean(), hits=RATE[hist].mean(0).tolist(),
                digest=sha256(out).hexdigest())


def screen(index, n):
    rng = np.random.default_rng([KEY, n, index])
    works = (5, 7, 9, 11)[index % 4]
    width = 12 if n == 7 else 20
    a = sh.market(rng, n, works, width)
    keys = rng.bit_generator.random_raw((7, a.m))
    w = sh.Work()
    init = w.run(a.plant, a.roots, keys[0], a.cost)
    f.replay(a.plant, a.roots, init)
    orders = a.plant.requests(rng, JOBS, width)
    test = rng.bit_generator.random_raw(R*a.m)
    result = dict(n=n, works=works, index=index, stock=a.m, start=w.as_dict(),
                  training={}, linked={}, reset={})
    methods = {"list": a.cost, "frozen": a.prices(init), "root_sqrt": a.prices(init, "sqrt")}
    terminals = {"start": init}
    for name in ARMS:
        path, meter = a.train(init, keys[1:], name)
        for b in path[1:]:
            f.replay(a.plant, a.roots, b)
        if name == "live":
            first = path[1]
            for g, b in enumerate(path[1:], 1):
                methods[f"g{g}"] = a.prices(b)
        if name == "fixed":
            assert np.array_equal(first, path[1])
        if name != "live":
            methods[f"from_{name}"] = a.prices(path[-1])
        terminals[name] = path[-1]
        result["training"][name] = dict(**meter.as_dict(), exact=[a.value(x) for x in path],
                                        digest=sha256(np.stack(path)).hexdigest())
    # Static initial-price deletion, starting with the largest feasible library.
    ww = sh.Work()
    all_types = np.broadcast_to((a.plant.reach > 0).astype(np.uint8), init.shape)
    whole = ww.run(a.plant, a.roots, keys[0], methods["frozen"], all_types)
    f.replay(a.plant, a.roots, whole)
    terminals["whole"] = whole
    result["whole"] = dict(**ww.as_dict(), exact=a.value(whole))
    methods["from_whole"] = a.prices(whole)
    for name, bank in terminals.items():
        w = sh.Work()
        union = a.link(orders, bank)
        f.replay(a.plant, orders, union)
        final = w.run(a.plant, orders, test[:JOBS], a.cost, union)
        f.replay(a.plant, orders, final)
        result["linked"][name] = dict(**w.as_dict(), modular=((union-orders) @ a.cost).mean(),
                                       trimmed=((final-orders) @ a.cost).mean())
    for name, basis in [("direct", None), ("all_joint", np.broadcast_to(all_types[0], orders.shape))]:
        w = sh.Work()
        final = w.run(a.plant, orders, test[:JOBS], a.cost, basis)
        f.replay(a.plant, orders, final)
        result["linked"][name] = dict(**w.as_dict(), trimmed=((final-orders) @ a.cost).mean())
    for name, prices in methods.items():
        result["reset"][name] = reset(a, orders, test, prices)
    return result


def summarize(rows):
    def stats(name):
        values = [v["reset"][name] for v in rows]
        h = np.mean([v["hits"] for v in values], 0)
        return dict(rates=h.mean(0).tolist(), exact=float(np.mean([v["exact"] for v in values])),
                    star=(np.where(h >= .5, np.arange(len(h))[:, None]+1, 0).max(0)).tolist())
    reset_stats = {k: stats(k) for k in rows[0]["reset"]}
    training = {k: np.mean([v["training"][k]["exact"] for v in rows], 0).tolist() for k in ARMS}
    trim = {k: np.mean([v["linked"][k]["trimmed"] for v in rows]) for k in rows[0]["linked"]}
    d = reset_stats["g6"]
    earlier = ["frozen"]+[f"g{g}" for g in range(1, 7)]
    costs = [reset_stats[k]["exact"] for k in earlier]
    fixed = [v for k, v in reset_stats.items() if not k.startswith("g")]
    gates = dict(records=sum(x <= min(costs[:i])*.995 for i, x in enumerate(costs) if i) >= 3,
                 late=any(x <= min(costs[:i])*.995 for i, x in enumerate(costs) if i >= 5),
                 advantage=all(d["exact"] <= h["exact"]*.98 for h in fixed),
                 margin=all(d["rates"][j] >= h["rates"][j]+.02 for h in fixed for j in (0, 1)),
                 tail=all(d["rates"][2] >= h["rates"][2] for h in fixed),
                 star=all(d["star"][0] > h["star"][0] for h in fixed))
    return dict(reset=reset_stats, training=training, trimmed=trim, gates=gates)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    start = perf_counter()
    rows = []
    for n in (7, 8):
        for j in range(12):
            rows.append(screen(j, n))
            print(n, j, round(perf_counter()-start, 2), flush=True)
    names = ("inflate.py", "inflate_fast.cpp", "inflate_fast.py", "factory.cpp", "factory.py",
             "factory_share.py", "factory_trial.py", "FACTORY.md")
    sources = {k: sha256((f.HERE/k).read_bytes()).hexdigest() for k in names}
    data = dict(key=KEY, caps=CAPS, sources=sources, rows=rows, pooled=summarize(rows),
                by_size={str(n): summarize([r for r in rows if r["n"] == n]) for n in (7, 8)})
    print(data["pooled"]["gates"])
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    with (f.HERE/f"factory-{KEY}.json").open("x") as file:
        file.write(payload+"\n")
