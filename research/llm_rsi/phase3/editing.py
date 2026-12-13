"""Counterfactual editing experiment on public graphs. One trajectory per arm."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from time import perf_counter

import numpy as np

from .domain import HERE, public_graph, seed
from .editor import (START, NEUTRAL, Builder, Writer, brief, compile_builder,
                     deletions, edit, effects, priorities)
from .loop import ARMS, SWEEPS, fitness, play, signs
from .pilot import ATTEMPTS, digest, gate, measure
from .proposer import MODEL

SIZES = (64, 88, 112, 136, 160, 192)
STEPS, REPS = 6, 2


def graphs(key, role):
    if role not in ("scout", "jury", "monitor"):
        raise ValueError(role)
    return [public_graph(seed("edit", key, role, i, n), n, role == "monitor")
            for i in range(12 if role == "monitor" else 6) for n in SIZES]


def work(public, monitor):
    def cost(panel, times):
        return dict(restarts=times*len(panel), construction=times*sum(g.n for g in panel),
                    repair_scans=times*SWEEPS*sum(g.n for g in panel),
                    repair_edges=times*SWEEPS*sum(g.n*len(g.edges) for g in panel),
                    repair_slots=times*3*SWEEPS*sum(g.n**2 for g in panel))
    batch = Writer.batch*STEPS
    return dict(draws=batch, prompt_tokens=batch*Writer.window, output_tokens=batch*len(Writer.grammar),
                forward_positions=batch*(Writer.window+len(Writer.grammar)-1),
                improvement=cost(public, REPS*STEPS*(1+len(START)+Writer.batch)),
                monitor=cost(monitor, ATTEMPTS*(STEPS+1)))


def compare(engine, pool, programs, panel, reps):
    def one(rule):
        return play(engine, rule, panel, reps, compile_builder)
    return np.stack(list(pool.map(one, programs)))


def election(choices, table, actual):
    truth = signs(actual)
    return [sum(a == b for a, b in zip(signs(priorities(c, table).tolist()), truth, strict=True))
            for c in choices]


def check_prefix(states):
    """The first different editor can affect only the next round's solver."""
    promoted = 0
    for live, fixed in zip(states["adaptive"]["history"], states["first"]["history"], strict=True):
        for key in ("s", "masks", "scout", "jury", "table", "deleted", "merit", "winner"):
            if live[key] != fixed[key]:
                raise ValueError("unpaired prefix at "+key)
        for key in ("raw", "logp", "input_sha256"):
            if live["trace"][key] != fixed["trace"][key]:
                raise ValueError("unpaired proposals")
        if promoted and fixed["teacher"]:
            raise ValueError("the first editor changed")
        if not promoted and live["teacher"] != fixed["teacher"]:
            raise ValueError("different first choice")
        promoted += int(live["teacher"] != 0)
        if promoted == 2:
            return live["g"]
    return None


def editor_test(results, second):
    a, f = (results[arm]["metrics"][-1]["passes"] for arm in ("adaptive", "first"))
    checks = dict(second_used=second is not None and second < STEPS,
                  pass1=a["1"]["mean"]-f["1"]["mean"] >= .02,
                  pass4=a["4"]["mean"]-f["4"]["mean"] >= .02,
                  difficulty=a["1"]["d"] > f["1"]["d"],
                  retention=a["16"]["mean"] >= f["16"]["mean"])
    return dict(checks=checks, second=second, passed=all(checks.values()))


def evolve(engine, pool, model, key, arm, public):
    start = perf_counter()
    history = []
    policy, operator = START, NEUTRAL
    for g in range(1, STEPS+1):
        stamp = perf_counter()
        tests = compare(engine, pool, [policy]+deletions(policy), public, REPS)
        scout, jury = np.split(tests, 2, axis=1)
        table = effects(policy, scout)
        impacts = " ".join(map(str, table[:, 0]))
        flat = arm == "flat"
        text = brief(START, NEUTRAL, "unavailable") if flat else brief(policy, operator, impacts)
        proposals, trace = model.draw(key, g, text)
        values = priorities(operator, table)
        trials, masks = edit(key, g, policy, proposals, values, flat)
        trial = compare(engine, pool, trials, public, REPS)
        all_scores = np.concatenate([tests[:1], trial])
        narrow, full = np.split(all_scores, 2, axis=1)
        scores = all_scores if arm in ("strong", "flat") else narrow
        fit = fitness(scores)
        winner = max(range(len(fit)), key=fit.__getitem__)
        candidates = [operator]+[e for _, e in proposals]
        actual = fitness(jury[1:])
        merit = election(candidates, table, actual)
        revise = arm in ("adaptive", "strong") or (arm == "first" and operator == NEUTRAL)
        teacher = int(np.argmax(merit)) if revise else 0
        policy = ([policy]+trials)[winner]
        operator = candidates[teacher]
        row = dict(g=g, trace=trace, s=policy, v=operator, masks=masks,
                   winner=winner, teacher=teacher, merit=merit, table=table.tolist(),
                   deleted=actual, scout=fitness(narrow), jury=fitness(full),
                   predicted=(fit[winner][0]-fit[0][0])/scores[0].size,
                   realized=float((full[winner] == 0).mean()-(full[0] == 0).mean()),
                   changed_editor=bool(np.ptp(values)>0), seconds=perf_counter()-stamp)
        history.append(row)
        print(arm, g, winner, teacher, fitness(narrow)[winner], fitness(full)[winner],
              "editor", operator, round(row["seconds"], 1), flush=True)
    return dict(history=history, seconds=perf_counter()-start)


def evaluate(engine, pool, panel, row):
    start = perf_counter()
    policies = [START]+[h["s"] for h in row["history"]]
    hits = (compare(engine, pool, policies, panel, ATTEMPTS) == 0).sum(axis=2)
    metrics = []
    for g, counts in enumerate(hits):
        metrics.append(dict(hits=counts.tolist(), passes=measure(counts, SIZES), gap=0,
                            lost=int(((hits[g-1]>0) & (counts==0)).sum()) if g else 0))
    return dict(**row, metrics=metrics, monitor_seconds=perf_counter()-start)


def run(key, out, freeze_editor=False):
    start = perf_counter()
    with (MODEL/"model.safetensors").open("rb") as f:
        weights = file_digest(f, "sha256").hexdigest()
    if weights != json.loads((HERE/"inventory.json").read_bytes())["model"]["weights_sha256"]:
        raise ValueError("wrong weights")
    sources = {f.name: sha256(f.read_bytes()).hexdigest() for f in HERE.iterdir()
               if f.suffix in {".py", ".cpp"} or f.name in {"CYCLE1.md", "FREEZE_EDITOR.md"}}
    engine, model = Builder(), Writer()
    public = graphs(key, "scout")+graphs(key, "jury")
    with ThreadPoolExecutor(6) as pool:
        arms = ARMS+("first",) if freeze_editor else ARMS
        states = {a: evolve(engine, pool, model, key, a, public) for a in arms}
        if freeze_editor:
            second = check_prefix(states)
        lock = digest(states)
        print("Fixed histories", lock, flush=True)
        transfer = graphs(key, "monitor")
        results = {a: evaluate(engine, pool, transfer, row) for a, row in states.items()}
    report = dict(seed=key, weights=weights, sources=sources, runtime=model.setup,
                  history_sha256=lock, per_arm=work(public, transfer), results=results,
                  gate=gate(results, "changed_editor", active=True), total_seconds=perf_counter()-start)
    if freeze_editor:
        report["editor_test"] = editor_test(results, second)
        print(report["editor_test"])
    for a, row in results.items():
        print(a, [(sum(m["hits"]), round(m["passes"]["4"]["mean"], 4), m["passes"]["1"]["d"])
                  for m in row["metrics"]])
    print(report["gate"])
    with out.open("x") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, default=5201)
    cli.add_argument("--freeze-editor", action="store_true")
    args = cli.parse_args()
    key = args.seed
    out = HERE/f"editing-{key}.json"
    if out.exists():
        raise FileExistsError(out)
    run(key, out, args.freeze_editor)
