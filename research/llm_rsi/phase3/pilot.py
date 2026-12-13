"""One public discovery pass. Only completed histories can enter the transfer monitor."""

import argparse
from hashlib import file_digest, sha256
import json
from math import comb
from time import perf_counter

import numpy as np

from .domain import HERE, INITIAL, Engine
from .loop import ARMS, K, SIZES, SWEEPS, TRIES, evolve, panel, play
from .proposer import BATCH, GRAMMAR, MODEL, PROMPT, TEMP, Proposer

ATTEMPTS = 16
KS = (1, 4, 16)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def measure(hits, sizes=SIZES):
    counts = np.asarray(hits).reshape(-1, len(sizes))
    if counts.dtype.kind not in "iu" or not len(counts) or not ((0 <= counts) & (counts <= ATTEMPTS)).all():
        raise ValueError("invalid hit counts")
    out = {}
    for k in KS:
        denom = comb(ATTEMPTS, k)
        numer = np.array([denom-comb(ATTEMPTS-c, k) for c in range(ATTEMPTS+1)])[counts]
        total = numer.sum(axis=0)
        d = max((n for n, x in zip(sizes, total) if 2*x >= len(counts)*denom), default=0)
        out[str(k)] = dict(mean=float(numer.mean()/denom), rung=(total/(len(counts)*denom)).tolist(), d=d)
    return out


def monitor(engine, graphs, history):
    start = perf_counter()
    old, metrics = None, []
    for rule in [INITIAL]+[h["s"] for h in history]:
        counts = (play(engine, rule, graphs, ATTEMPTS) == 0).sum(axis=1)
        metrics.append(dict(hits=counts.tolist(), passes=measure(counts), gap=0,
                            lost=0 if old is None else int(((old > 0) & (counts == 0)).sum())))
        old = counts
    return dict(metrics=metrics, seconds=perf_counter()-start)


def gate(results, change="changed_tests", active=False):
    def series(arm, k="1", field="mean"):
        return [m["passes"][k][field] for m in results[arm]["metrics"]]

    checks = {}
    for arm in ("strong", "adaptive"):
        seq = series(arm)
        checks[arm] = dict(positive_steps=sum(a < b for a, b in zip(seq, seq[1:])) >= 3,
                           retention=series(arm, "16")[-1] >= series(arm, "16")[0],
                           exact=all(m["gap"] == 0 for m in results[arm]["metrics"]))
        for control in ("flat", "static"):
            for k in ("1", "4"):
                checks[arm][f"pass{k}_vs_{control}"] = series(arm, k)[-1]-series(control, k)[-1] >= .02
            checks[arm][f"d_vs_{control}"] = series(arm, "1", "d")[-1] > series(control, "1", "d")[-1]
    history = results["adaptive"]["history"]
    checks["adaptive"]["uses_new_"+change.removeprefix("changed_")] = any(
        h[change] for h in (history[1:] if active else history[:-1]))
    return dict(checks=checks, passed=all(all(row.values()) for row in checks.values()))


def work(key):
    suite = panel(key, "scout")+panel(key, "jury")
    def cost(graphs, reps):
        return dict(restarts=len(graphs)*reps, state_scans=sum(g.n for g in graphs)*SWEEPS*reps,
                    edge_visits=sum(g.n*len(g.edges) for g in graphs)*SWEEPS*reps,
                    color_slots=sum(3*g.n**2 for g in graphs)*SWEEPS*reps)
    return dict(draws=BATCH*K, prompt_tokens=K*BATCH*PROMPT, output_tokens=K*BATCH*len(GRAMMAR),
                forward_positions=K*BATCH*(PROMPT+len(GRAMMAR)-1),
                improvement=cost(suite, K*(1+BATCH)*TRIES),
                monitor=cost(panel(key, "monitor"), (K+1)*ATTEMPTS))


def run(key, out):
    start = perf_counter()
    with (MODEL/"model.safetensors").open("rb") as f:
        weights = file_digest(f, "sha256").hexdigest()
    if weights != "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f":
        raise ValueError("weight mismatch")
    sources = {f.name: sha256(f.read_bytes()).hexdigest() for f in HERE.iterdir()
               if f.suffix in {".py", ".cpp"} or f.name == "DESIGN.md"}
    engine, proposer = Engine(), Proposer()
    results = {arm: evolve(engine, proposer, key, arm) for arm in ARMS}
    lock = digest(results)
    print("Histories fixed", lock)
    graphs = panel(key, "monitor")
    for arm in ARMS:
        data = results[arm]
        scores = monitor(engine, graphs, data["history"])
        data["metrics"], data["monitor_seconds"] = scores["metrics"], scores["seconds"]
        for h, old, new in zip(data["history"], data["metrics"], data["metrics"][1:]):
            h["monitor_gain"] = new["passes"]["1"]["mean"]-old["passes"]["1"]["mean"]
        print(arm, [[round(m["passes"][str(k)]["mean"], 4) for k in KS]
                    +[m["passes"]["1"]["d"]] for m in data["metrics"]])
    report = dict(seed=key, sources=sources, weights=weights, runtime=proposer.setup,
                  temperature=TEMP, history_sha256=lock, per_arm=work(key), results=results,
                  gate=gate(results), total_seconds=perf_counter()-start)
    print(report["gate"])
    with out.open("x") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, default=5101)
    key = cli.parse_args().seed
    out = HERE/f"pilot-{key}.json"
    if out.exists():
        raise FileExistsError(out)
    run(key, out)
