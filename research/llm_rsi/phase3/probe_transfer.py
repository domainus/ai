"""The teacher has to improve what a new learner can learn on an independent queue."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import probe_fit as fit, probe_menu as menu, probe_trace as tr
from . import radius_score as rs, xor_search
from .domain import HERE

KEY = 9194
OUT = HERE / f"probe-reset-{KEY}.json"
LADDER = (42, 48, 54, 60, 66)
FILES = ("domain.py", "probe_menu.py", menu.OUT.name, "probe_fit.py", "probe_trace.py",
         "probe_rules.py", "probe_transfer.py", "pooled.py", "xor.cpp", "xor.py", "fence.cpp",
         "fence.py", "xor_search.py", "radius.py", "radius_score.py", "radius-reset-9183.json")


def prices(rows):
    def rate(records, mode, field):
        return sum(r[mode][field] for r in records)/sum(r[mode]["cases"] for r in records)
    out = {}
    for k, items in rows.items():
        out[k] = dict(paid=rate(items, "paid", "exact"), student=rate(items, "next", "calls"),
                      student_nodes=rate(items, "next", "nodes"))
        if "full" in items[0]:
            out[k].update(teacher=rate(items, "full", "calls"),
                          teacher_nodes=rate(items, "full", "nodes"))
    return out


def summarize(rows, p):
    table = {}
    for k in (*rows[0]["data"], "raw_beam", "unique_beam"):
        if k.endswith("_beam"):
            r = np.array([h["beam"][k[:-5]]["rates"] for h in rows])
        else:
            a = [h["data"][k] for h in rows]
            r = rs.RATE[np.array([v["hits"] for v in a])].mean((1, 2))
            spot = [np.mean(v["false"])/(rs.MAPS*rs.TRIES) for v in a]
        star = max([0]+[t for t, z in zip(LADDER, r, strict=True) if z[0] >= .50])
        table[k] = dict(rates=r.mean(0).tolist(), by_t=r.tolist(), star=star)
        if not k.endswith("_beam"):
            table[k]["spot_gap"] = float(np.mean(spot))

    def record(z, delta):
        return (1+np.flatnonzero(z[1:]-np.maximum.accumulate(z)[:-1] >= delta)).tolist()

    fixed = ("g0", *fit.CONTROL)
    comp = (*fixed, "rotate", "half", "start", "demo", "soft",
            "raw_beam", "unique_beam", "direct_g6", *("direct_"+k for k in fit.CONTROL))
    rates = {k: np.array(v["rates"]) for k, v in table.items()}
    teacher = record(-np.array([p[k]["teacher"] for k in fit.G]), .03)
    student = record(np.array([rates[k][0] for k in fit.G]), .005)
    swaps = []
    for g in fit.FORK:
        gap = min(rates[f"g{g}"][0]-rates[f"{s}{g}"][0] for s in ("zero", "lag"))
        swaps.append(float(gap))
    flags = dict(compression=len(teacher) >= 3 and max(teacher) >= 4
                 and p["g6"]["teacher"]+.05 <= min(p[k]["teacher"] for k in fixed),
                 transfer=p["g6"]["student"]+.05 <= min(p[k]["student"] for k in (*fixed, "rotate", "half")),
                 growth=len(student) >= 3 and max(student) >= 4,
                 margin=bool(((rates["g6"]-np.max([rates[k] for k in comp], 0)) >= [.02, .02, 0]).all()),
                 frontier=table["g6"]["star"] > max(table[k]["star"] for k in comp),
                 causal=sum(v >= .005 for v in swaps) >= 2)
    return dict(table=table, price=p, teacher_records=teacher, student_records=student,
                swaps=swaps, flags=flags, passed=all(flags.values()))


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    clock = perf_counter()
    hashes = {k: sha256((HERE/k).read_bytes()).hexdigest() for k in FILES}
    f, teachers, train = fit.build()
    actors, transfer = fit.transfer(f, teachers)
    actors["start"] = [8*tr.OPTIONS]
    actors["soft"] = [3*tr.OPTIONS]
    actors["demo"] = [np.array(json.loads((HERE/"radius-reset-9183.json").read_bytes())["demo"])]
    price = prices(transfer["rows"])
    print("Teacher and student tests", round(perf_counter()-clock, 1))
    for k in (*fit.G, *fit.CONTROL):
        print(k, np.round([price[k][y] for y in ("teacher", "paid", "student")], 3))
    xor_search.functions()
    ladder = []
    with ThreadPoolExecutor(9) as pool:
        for t in LADDER:
            item = rs.evaluate(pool, KEY, t, actors)
            ladder.append(item)
            print(t, round(item["actor_seconds"], 2), round(item["beam_seconds"], 2))
    summary = summarize(ladder, price)
    data = dict(key=KEY, hashes=hashes, stages=[fit.TRAIN, fit.RESET, fit.CHECK], cap=tr.LIMIT,
                train=train, transfer=transfer, weights={k: v.scores.tolist() for k, v in teachers.items()},
                actors={k: np.array(v).tolist() for k, v in actors.items()}, ladder=ladder,
                report=summary, seconds=perf_counter()-clock)
    with OUT.open("x") as file:
        print(json.dumps(data, separators=(",", ":"), allow_nan=False), file=file)
    print(OUT.stat().st_size, summary["flags"], summary["swaps"])
    for k, a in summary["table"].items():
        print(k, np.round(100*np.array(a["rates"]), 2), a["star"])


if __name__ == "__main__":
    run()
