"""Hash, replay and recount public training evidence without opening a challenge."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from . import design as d
from . import protocol as p
from . import public
from .loop import accepted, curriculum
from .model import Shape
from .pilot_audit import recount, verify
from .runtime import rng, sha, write
from .syntax import STEPS, check_programs
from .views import JUDGES, probabilities, rotations


def require(ok, note):
    if not ok:
        raise ValueError(note)


def read(path):
    return json.loads(path.read_bytes())


def fields(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def equal(a, b, name):
    if a.dtype != b.dtype or not np.array_equal(a, b):
        raise ValueError(name)


def expected():
    files = {"config.json", "fit.npz", f"policy_{p.STEPS}.npz"}
    for prefix in ("", "judge0_", "judge1_", "judge2_"):
        files.update(f"{prefix}examples_{j}.npz" for j in range(0, p.STEPS, 128))
    for j in range(3):
        files.update((f"judge{j}.npz", f"judge{j}_trace.npz"))
    for g in p.HISTORY:
        files.add(f"public_{g}.npz")
        for arm in d.ARMS:
            files.update(f"fit/{arm}/{g}/{suffix}" for suffix in
                         ("policy.npz", "budget.json", "targets.npz"))
            if arm in d.RECURSIVE:
                files.add(f"fit/{arm}/{g}/slates.npz")
    return files


def trace(values, steps):
    require(values.shape == (steps, 2) and np.isfinite(values).all()
            and (values >= 0).all() and np.any(values[:, 1] > 0), "optimization trace")


def public_inputs(root):
    groups = {role: [] for role in public.ROLES}
    worst, sampled = 0., 0
    for prefix in ("", "judge0_", "judge1_", "judge2_"):
        role = "judge" if prefix else "foundation"
        tracefile = f"{prefix}trace.npz" if prefix else "fit.npz"
        record = fields(root/tracefile)
        trace(record["loss_norm"], p.STEPS)
        counts = np.zeros(4, np.int64)
        size = 128*d.BATCH
        for j in range(0, p.STEPS, 128):
            b = fields(root/f"{prefix}examples_{j}.npz")
            x, z = b["tasks"], b["z"]
            require(len(x) == size and public.partition(x, role).all(), role)
            groups[role].append(public.key(x))
            check_programs(x, z)
            y = public.grade(x, z)
            if prefix:
                equal(y, b["labels"], "judge training labels")
                equal(np.sort(b["order"]), np.arange(size), "judge example permutation")
                counts += np.bincount(y, minlength=4)
                sampled += size//4
                worst = max(worst, recount(x[3*size//4:], z[3*size//4:], b["raw"],
                                           b["digits"], b["lp"]))
            else:
                require((y == public.EXACT).all(), "bad demonstration")
        if prefix:
            equal(record["counts"], counts, "judge class counts")
    banks = []
    for g in p.HISTORY:
        bank = fields(root/f"public_{g}.npz")
        x, z, q = (bank[k] for k in ("anchors", "answers", "tasks"))
        require(len(x) == d.SUPERVISED and len(q) == d.GROUPS, "input lengths")
        require(public.partition(q, "query").all() and public.partition(x, "anchor").all(),
                "public role")
        groups["query"].append(public.key(q))
        groups["anchor"].append(public.key(x))
        require((public.grade(x, z) == public.EXACT).all(), "bad anchor")
        banks.append((q, (x, z)))
    counts, keys = {}, {}
    for name, chunks in groups.items():
        keys[name], freq = np.unique(np.concatenate(chunks), return_counts=True)
        counts[name] = dict(rows=int(freq.sum()), distinct=int(len(freq)), maximum=int(freq.max()))
    pairs = {a+"-"+b: int(np.intersect1d(keys[a], keys[b], assume_unique=True).size)
             for a, b in combinations(keys, 2)}
    require(not any(pairs.values()), "public leakage")
    return banks, dict(keys=counts, intersections=pairs, draws=sampled, max_lp_delta=worst)


def check_slate(row, q, arm, seed, g):
    equal(row["queries"], q, "query order")
    n = d.WIDTH*d.GROUPS
    x = np.repeat(q, d.WIDTH, axis=0)
    hot = rng("temperature", seed, g).permutation(d.GROUPS) < d.exploration(arm, g)
    equal(row["hot"], hot, "temperature allocation")
    active = np.repeat(hot, d.WIDTH)
    views = rotations(rng("present", seed, g), x)
    views[~active] = 0
    if arm == "native":
        views.fill(0)
    equal(row["views"], views, "presentation")
    equal(row["digits"], rng("policy", seed, g).random((n, STEPS)), "slate digits")
    coin = rng("guard", seed, g).integers(3, size=n, dtype=np.int8)
    equal(row["coin"], coin, "admission coin")
    gap = recount(x, row["z"], row["raw"], row["digits"], row["lp"],
                  np.where(active[:, None], d.TEMPERATURE, 1.))
    raw = row["logits"]
    require(raw.shape == (n, 3, 4) and np.isfinite(raw).all(), "classifier output")
    scores = probabilities(raw)
    if arm == "rank":
        index = np.argmax(scores.sum(1).reshape(-1, d.WIDTH)/3, axis=1)
    else:
        # No grading of imperfect training slates until the full freeze.
        if arm == "perfect":
            ok = public.grade(x, row["z"]) == public.EXACT
        else:
            ok = (scores >= d.CUTOFF).sum(1) >= 2+(coin != 0)
        index = np.min(np.where(ok.reshape(-1, d.WIDTH), np.arange(d.WIDTH), d.WIDTH), axis=1)
        index[index == d.WIDTH] = -1
    equal(row["winner"], index, "selector")
    return gap, dict(hot=int(hot.sum()), rotated=int((views != 0).sum()), taught=int((index >= 0).sum()))


def check_visits(root, members, seed, banks):
    rows, replay = [], {}
    worst, seen = 0., 0
    for arm in d.ARMS:
        past = []
        last = members[f"policy_{p.STEPS}.npz"]
        for g, (q, (x, z)) in enumerate(banks, 1):
            base = root/"fit"/arm/str(g)
            charge = d.work(arm)
            approved = None
            pair = (x, z) if arm == "sft" else (x[:d.ANCHORS], z[:d.ANCHORS])
            if arm in d.RECURSIVE:
                row = fields(base/"slates.npz")
                gap, info = check_slate(row, q, arm, seed, g)
                charge.update(info)
                worst = max(worst, gap)
                seen += len(row["z"])
                approved = accepted(row)
            data = fields(base/"targets.npz")
            metrics = data.pop("loss_norm")
            trace(metrics, d.UPDATES)
            target = curriculum(arm, seed, g, pair, past, approved)
            require(data.keys() == target.keys(), "extra target columns")
            for k in data:
                equal(data[k], target[k], "target "+k)
            src = data["source"]
            count = int((src > 0).sum())
            old = int((src < 0).sum())
            require(count == charge.get("taught", 0) and len(src) == charge["targets"],
                    "target exposure")
            if arm in d.RECURSIVE:
                past.append(pair)
                require(old == (d.HISTORY if arm != "recent" and g > 1 else 0), "replay count")
                if old:
                    pos = np.flatnonzero(src < 0)
                    ref = [pos, *(data[k][pos] for k in sorted(data))]
                    for a, b in zip(ref, replay.setdefault(g, ref), strict=True):
                        equal(a, b, "unpaired replay")
            digest = members[f"fit/{arm}/{g}/policy.npz"]
            require(digest != last, "unchanged checkpoint")
            last = digest
            charge.update(seed=seed, arm=arm, visit=g, pseudo=count, retained=old,
                          checkpoint=digest, loss=float(metrics[:, 0].mean()),
                          norm=float(metrics[:, 1].mean()))
            require(read(base/"budget.json") == charge, "cost or step record")
            rows.append(charge)
    for arm in ("recent", "frozen"):
        require(members[f"fit/{arm}/1/policy.npz"] == members["fit/early/1/policy.npz"],
                "unpaired first visit")
    for arm in ("early", "late"):
        counts = Counter()
        for row in rows:
            if row["arm"] == arm:
                counts.update(dict(hot=row["hot"]*d.WIDTH, rotated=row["rotated"]))
        require(counts == {"hot": 15360, "rotated": 30720}, "schedule exposure")
    return dict(updates=len(rows), optimizer_steps=sum(r["steps"] for r in rows),
                flops=sum(r["training_flops"] for r in rows), draws=seen, max_lp_delta=worst)


def audit(folder, seed, bound):
    require(seed in p.RUNS, "seed")
    root = folder/"trained"/str(seed)
    replicate = folder/f"repeats/{seed}.json"
    digest = sha(replicate)
    members = verify(root, digest)
    require(set(members) == expected(), "registered archive membership")
    config = read(root/"config.json")
    expected_config = dict(study="phase2-trial1", seed=seed, design=d.config(), roles=public.ROLES,
                           steps=p.STEPS, peak=p.POLICY_PEAK, judge_peak=p.JUDGE_PEAK,
                           expense={a: d.work(a) for a in d.ARMS}, runtime=bound["runtime"])
    require(config == json.loads(json.dumps(expected_config)), "configuration or provenance")
    banks, inputs = public_inputs(root)
    visits = check_visits(root, members, seed, banks)
    f = Shape().flops()
    setup = (3*p.STEPS*d.BATCH*(f+sum(a.flops() for a in JUDGES))+inputs["draws"]*f)
    require(setup == 22517506363097088 and visits["flops"] == 3518360369233920, "cost")
    return dict(seed=seed, files=len(members), bytes=sum((root/k).stat().st_size for k in members),
                manifest=digest, config=members["config.json"], setup=setup,
                public=inputs, visits=visits)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("seed", type=int, choices=p.RUNS)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    lock = read(Path(__file__).parent/"trial1"/"producer.json")
    result = audit(args.folder, args.seed, lock)
    write(args.dest, result)
    print("audited", args.seed, result["manifest"], sha(args.dest))
