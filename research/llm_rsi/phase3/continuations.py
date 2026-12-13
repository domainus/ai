"""One-pass public experiment with changing proof teachers."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

from . import cases as c, teaching as t
from .domain import HERE, seed
from .offspring import start
from .pilot import digest, measure


def trial(args):
    graph, menu, systems, root = args
    p = c.Problem(graph)
    proofs = set()
    lengths = {name: [] for name in systems}
    fingerprints = sha256()
    physical = split_nodes = 0
    for j in range(16):
        key = seed(root, j)
        ran = {}
        for name, (policy, cap) in systems.items():
            if (policy, cap) not in ran:
                z = p.solve(menu, policy, cap, key)
                physical += 1
                split_nodes += cap if z is None else len(z)
                if z is not None and z not in proofs:
                    c.verify(graph, z, cap)
                    proofs.add(z)
                ran[policy, cap] = z
            path = ran[policy, cap]
            fingerprints.update(repr(path).encode())
            lengths[name].append(0 if path is None else len(path)+1)
    return lengths, [len(proofs), fingerprints.hexdigest(), physical, split_nodes]


def evaluate(key, menu, systems, pool):
    root = seed("branch-monitor", key)
    graphs = t.panel(root, t.WORLDS, True, pool)
    tasks = [(g, menu, systems, seed(root, i)) for i, g in enumerate(graphs)]
    audits, counts = [], {name: [] for name in systems}
    for i, (lengths, check) in enumerate(pool.map(trial, tasks)):
        audits.append(check)
        for name in systems:
            counts[name].append(lengths[name])
        if (i+1) % 14 == 0:
            print(i+1, "transfer graphs checked", flush=True)
    metrics = {}
    for name, cells in counts.items():
        hits = [sum(v > 0 for v in row) for row in cells]
        result = measure(hits, t.RUNGS)
        metrics[name] = dict(passes=result, hits=hits, paths=bytes(sum(cells, [])).hex(), gap=0)
        print(name, [round(row["mean"], 4) for row in result.values()], result["1"]["d"])
    return dict(graphs=digest(graphs), checks=audits, results=metrics)


def eligible(records, scores):
    verdict = {}
    for reg, rows in records.items():
        def scalar(a, k="1", field="mean"):
            return scores[a]["passes"][k][field]

        def clears(a, b):
            return (all(scalar(a, k)-scalar(b, k) >= .02 for k in ("1", "4"))
                    and scalar(a, "1", "d") > scalar(b, "1", "d"))

        line = ["G0"]+[f"{reg}.self.{j}" for j in range(1, t.STEPS+1)]
        final = line[-1]
        verdict[reg] = dict(
            positive=sum(scalar(a) < scalar(b) for a, b in zip(line, line[1:])) >= 3,
            retained=scalar(final, "16") >= scalar("G0", "16"),
            flat=clears(final, f"{reg}.pool"), static=clears(final, f"{reg}.static.{t.STEPS}"),
            changed=any((t.contrast(z["costs"][0]) != t.contrast(z["costs"][1])).any()
                        for item in rows[1:] for z in item["examples"] if z is not None),
            reset=all(scalar("reset."+final, k) > scalar(f"reset.{reg}."+b, k)
                      for k in ("1", "4") for b in ("initial", "static", "first", "self.1")),
            heuristic=all(scalar(final, k) > scalar("heuristic", k) for k in ("1", "4")),
            checked=all(v["gap"] == 0 for v in scores.values()))
    return dict(passed=all(all(x.values()) for x in verdict.values()), checks=verdict)


def budget():
    n = len(t.RUNGS)
    req = (t.STEPS+2)*t.Tactics.batch
    return dict(proposals=req, padded=t.Tactics.window*req, generated=len(t.Tactics.grammar)*req,
                forward_positions=(t.Tactics.window+len(t.Tactics.grammar)-1)*req,
                training={k: n*t.REPEATS*t.STEPS*c.WIDTH*v for k, v in t.REGIMES.items()},
                reset_per_teacher={k: n*t.REPEATS*2*c.WIDTH*v for k, v in t.REGIMES.items()},
                deployment_per_system=n*t.WORLDS*16*t.BUDGET,
                matched_G0={k: n*t.WORLDS*16*t.pooled(v) for k, v in t.REGIMES.items()})


def run(key, out):
    tic = perf_counter()
    source = start(["CONTINUATIONS.md"])
    writer = t.Tactics()
    traces = [writer.propose(key, i+1) for i in range(t.STEPS+2)]
    seconds = {"model": perf_counter()-tic}
    with ProcessPoolExecutor(8) as pool:
        mid = perf_counter()
        school = t.schooling(key, traces[:-2], pool)
        seconds["school"] = perf_counter()-mid
        mid = perf_counter()
        resets = t.resets(key, traces[-2], school, pool)
        seconds["reset"] = perf_counter()-mid
        systems = t.options(school)
        for reg, reset in resets.items():
            for who, student in reset["students"].items():
                systems[f"reset.{reg}.{who}"] = student, t.BUDGET
        histories = dict(school=school, resets=resets, traces=traces, systems=systems)
        freeze = digest(histories)
        print("Fixed before public transfer", freeze, flush=True)
        mid = perf_counter()
        transfer = evaluate(key, t.roster(traces[-1]), systems, pool)
        seconds["transfer"] = perf_counter()-mid
    gate = eligible(school, transfer["results"])
    print(gate)
    seconds["total"] = perf_counter()-tic
    record = dict(seed=key, source=source, runtime=writer.setup, histories=histories, freeze=freeze,
                  monitor=transfer, gate=gate, seconds=seconds, per_arm=budget())
    with out.open("x") as f:
        json.dump(record, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    seed_ = parser.parse_args().seed
    run(seed_, HERE/f"continuations-{seed_}.json")
