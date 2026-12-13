"""Single public pass. Lock solver and test choices before building the shifted panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import peer as p, reviewer as r, instruments as ins, experience as e
from .assembly import options, decode
from .patches import SOLVER
from .relearn import AuditedBuilder

TEACH, APPLY, PANELS = 12, 24, 2


def tokens():
    s = 36+TEACH+APPLY
    m = p.STEPS+TEACH
    padded = (s+m)*r.Designer.window*e.N
    output = e.N*(s*len(SOLVER)+m*len(r.FORM))
    return dict(draws=e.N*(s+m), padded=padded, output=output, forwards=padded+output-e.N*(s+m))


def material(key, role, i):
    return e.seed("reviewer", key, role, i)


def sample(key, writer, bench, probe, role, count):
    rows = []
    for i in range(count):
        child = material(key, role, i)
        programs, trace = writer.write(child, "donor")
        menu = options(child, programs)
        panels = ("student",) if role == "application" else ("student", "peer")
        moments = np.stack([ins.measure(probe, bench.pool, child, menu, t) for t in panels])
        record = dict(trace=trace, scores=r.signals(moments).tolist(),
                      trace_sha256=sha256(moments.astype("<i4").tobytes()).hexdigest(),
                      starts=moments.size//ins.WIDTH, hits=int((moments[..., 1] == 0).sum()))
        if role == "practice":
            raw = bench.run(menu, e.panel(child, "jury", 3), 1, "practice")
            record["full"] = [(raw[q][:, 0] == 0).astype(int).tolist() for q in menu]
        rows.append(record)
        if (i+1) % 6 == 0:
            print(role, i+1)
    return rows


def drafts(key, writer, role, count):
    return [writer.rules(material(key, role, i))[1] for i in range(count)]


def monitor(key, bench, rows):
    results = []
    for i, row in enumerate(rows):
        child = material(key, "application", i)
        menu = options(child, decode(row["trace"]))
        suite = e.panel(child, "monitor", PANELS)
        raw = bench.run(menu, suite, e.ATTEMPTS, "monitor")
        results.append([(raw[q] == 0).sum(1).tolist() for q in menu])
        if (i+1) % 3 == 0:
            print("monitor", i+1)
    return results


def recount(d):
    key = d["seed"]
    history = p.discover(key, d["practice"], d["drafts"])
    assert e.digest(history) == e.digest(d["history"])
    assert e.digest([d["practice"], d["drafts"], history]) == d["frozen"]
    choices = p.ready(key, history, d["teaching"], d["transfer"], d["application"])
    assert e.digest(choices) == e.digest(d["choices"])
    assert e.digest([d["frozen"], d["teaching"], d["transfer"], d["application"], choices]) == d["fixed"]
    result = p.report(history, choices, d["monitor"], d["certificates"])
    assert result == d["report"]
    assert tokens() == d["tokens"]
    assert sum(row["runs"]*row["starts"] for row in d["costs"]) == sum(map(sum, d["certificates"]))
    return result


def run(key):
    dest = e.HERE/f"crossed-{key}.json"
    if dest.exists():
        raise FileExistsError(dest)
    clock = perf_counter()
    info, writer = e.start({"CROSS.md"}), r.Designer()
    with ThreadPoolExecutor(6) as pool:
        bench, probe = e.Bench(AuditedBuilder(), pool), ins.Recorder()
        practice = sample(key, writer, bench, probe, "practice", 36)
        proposals = drafts(key, writer, "draft", p.STEPS)
        history = p.discover(key, practice, proposals)
        frozen = e.digest([practice, proposals, history])
        print("frozen", frozen, round(perf_counter()-clock, 1))
        school = sample(key, writer, bench, probe, "teaching", TEACH)
        transfer = drafts(key, writer, "new", TEACH)
        serve = sample(key, writer, bench, probe, "application", APPLY)
        choices = p.ready(key, history, school, transfer, serve)
        fixed = e.digest([frozen, school, transfer, serve, choices])
        print("fixed", fixed, round(perf_counter()-clock, 1))
        results = monitor(key, bench, serve)
    matrix = bench.engine.matrix
    report = p.report(history, choices, results, matrix)
    d = dict(seed=key, **info, runtime=writer.setup, tokens=tokens(), practice=practice,
             drafts=proposals, history=history, frozen=frozen, teaching=school, transfer=transfer,
             application=serve, choices=choices, fixed=fixed, monitor=results, certificates=matrix,
             costs=bench.cost, report=report, seconds=perf_counter()-clock)
    with dest.open("x") as f:
        print(json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    short = school+practice+serve
    print(report["verdicts"], round(d["seconds"], 1), sum(v["starts"] for v in short))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, default=6001)
    run(cli.parse_args().seed)
