"""Learn to select another program. Test the replacement as a teacher before deployment."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from . import deletion_trial as bench, rescue as r, suffix as p
from .domain import HERE, seed

SOURCE, REPLACE, CHECK = 9213, 9214, 9215
OUT = HERE / f"rescue-{CHECK}.json"
FILES = ("RESCUE.md", "rescue.py", "rescue_trial.py", *bench.FILES)


def learn(history):
    x = np.vstack([a.features[j] for a, j in history])
    y = np.hstack([a.gains[j] for a, j in history])
    scale = x.std(0) + .02
    z = (x-x.mean(0))/scale
    return np.linalg.solve(z.T@z+80*np.eye(z.shape[1]), z.T@(y-y.mean()))/scale


def choose(a, policy, key, explore=False):
    rng = np.random.default_rng(seed("rescue-choices", key))
    pick = a.select(rng.random(len(a.id)))
    if isinstance(policy, str):
        if policy == "random":
            return pick
        raw = a.features[:, :32]
        if policy == "demo":
            z = raw @ p.demo()
        elif policy == "options":
            z = raw @ p.radius.START
        elif policy == "optimal":
            z = a.gains
        else:
            raise ValueError("policy")
    else:
        z = a.features @ policy
    top = a.select(z)
    if explore:
        return np.where(rng.random(len(top)) < .2, pick, top)
    return top


def fit(rooms):
    policies = {"g0": "demo", "random": "random", "options": "options", "optimal": "optimal"}
    record = {}
    for arm in ("live", "passive", "frozen", "fixed", "echo"):
        history = []
        code = "demo"
        trace = []
        for g, a in enumerate(rooms):
            use = dict(live=code, passive="random", frozen=policies.get("g1", "demo"),
                       fixed="demo", echo=policies.get("g"+str(max(0,g-1)), "demo"))[arm]
            if not g and arm == "frozen":
                use = "demo"
            j = choose(a, use, (SOURCE, g), explore=True)
            history.append((a, j))
            code = learn(history)
            trace.append(a.log(j))
            if arm == "live":
                policies[f"g{g+1}"] = code
        if arm != "live":
            policies[arm] = code
        record[arm] = trace
    return policies, record


def reset(a, policies):
    summaries, pupils = {}, {}
    for name, v in policies.items():
        idx = choose(a, v, REPLACE)
        summaries[name] = a.log(idx)
        pupils[name] = learn([(a, idx)])
    return summaries, pupils


def compare(generations, results):
    # One selection per active task. Differences measure added valid decisions per task.
    score = {k:v["chosen"]/v["tasks"] for k,v in results.items()}
    record = [i for i in range(1,7) if score[f"g{i}"] >= .01 + max(
        score[f"g{j}"] for j in range(i))]
    checks = dict(growth=len(record)>=3 and max(record)>=4,
                  gain=score["g6"] >= max(score[k] for k in generations)+.02,
                  edits=score["g6"] >= score["echo"]+.01)
    return dict(rate=score, new_records=record, checks=checks, passed=all(checks.values()))


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    rooms = [r.room((SOURCE,g), *bench.SCHOOLS[g%3], 384) for g in range(6)]
    policies, record = fit(rooms)
    transfer = r.room(REPLACE, 9, 29, 2048)
    first, pupils = reset(transfer, policies)
    final = r.room(CHECK, 10, 32, 3072)
    second = {name:final.log(choose(final, actor, CHECK)) for name,actor in pupils.items()}
    baseline = ("g0", "random", "options", "fixed", "frozen", "passive")
    direct, student = (compare(baseline, v) for v in (first, second))
    print("direct",direct,"child",student, flush=True)
    both = direct["passed"] and student["passed"]
    payload = dict(keys=[SOURCE, REPLACE, CHECK], records=record, replace=first, check=second,
                   direct=direct, student=student, advance=both,
                   policies={k:v if isinstance(v,str) else v.tolist() for k,v in policies.items()},
                   elapsed=perf_counter()-start,
                   hashes={f:sha256((HERE/f).read_bytes()).hexdigest() for f in FILES})
    with OUT.open("x") as file:
        print(json.dumps(payload, separators=(",", ":"), allow_nan=False), file=file)


if __name__ == "__main__":
    run()
