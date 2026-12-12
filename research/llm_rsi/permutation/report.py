"""Test the censored likelihood predictions separately from performance on entire unseen programs."""

from fractions import Fraction as Q
from math import isfinite
from statistics import mean

import numpy as np

from .audit import TABLE
from .prepare import producer
from .forecast import FORECAST as FORECAST_ARMS, HERE, NAMES, measurements, tolerance
from ..records import load
from ..signed.report import exact_mean, sampling_audit
from .decode import start, tickets
from ..signed.recount import recount
from ..exploration import comparison
from ..prepare import require
from ..report import difference
from ..policy import cost, F
from . import check, design, stress
from .design import ARMS, CANDIDATE, FAMILY, K, PROJECTED, SEARCH, SEEDS


def projection(bank):
    stats, ok = {}, True
    for arm in PROJECTED:
        rows = [bank[s, arm, g]["projection"] for g in range(1, K+1) for s in SEEDS]
        keys = ("error", "target_error", "body_error")
        for r in rows:
            require(r["rows"] == 35 and len(r["all"]) == 35 and
                    all(0 < p < 1 for p in r["all"]), "projection mass")
            require(all(isfinite(r[k]) and r[k] >= 0 for k in keys), "projection errors")
            ok &= max(r[k] for k in keys) <= 1e-5
        stats[arm] = {"rows": sum(r["rows"] for r in rows), **{k: max(r[k] for r in rows) for k in keys}}
        for k in ("offset_rank", "surface_rank", "first_rank", "all"):
            stats[arm][k] = [float(np.mean([bank[s, arm, g]["projection"][k] for s in SEEDS]))
                             for g in range(1, K+1)]
    return {"arms": stats, "pass": ok}


def evidence(row, g, arm):
    x = np.asarray(row["scores"])
    total = (1 << 28)*g**2
    batch = np.tile(design.BATCH, 5)
    require(x.shape == (40, 8) and x.dtype.kind == "i" and (x >= 262144).all()
            and (x <= total).all() and (x.sum(1) == total).all()
            and np.array_equal(row["batch"], batch), "ticket layout")
    z = np.flatnonzero(batch)
    i = z, TABLE[3+z//8, z % 8]
    other = x.copy()
    other[i] = -1
    require(np.array_equal(x[i]-other[z].max(1), row["margins"]) and
            np.array_equal(x[i]/total, row["all"]), "score margins or law")
    for field in ("kept", "passing", "complete"):
        v = np.asarray(row[field])
        require(v.shape == (40,) and v.dtype.kind == "i" and np.all((v >= 0) & (v <= batch)),
                "visit counts")
    retained = row["complete"] if arm.endswith("_gate") else row["passing"] if arm == "pass" else batch
    require(np.array_equal(row["kept"], retained), "retention rule")
    if arm in design.BALANCED:
        require(np.array_equal(row["complete"], batch), "incomplete designed lists")
    return x


def initial_gap(bank):
    y = np.arange(24, 64)
    exposed = y[y % 8 != 0]
    truth = (exposed-24, TABLE[exposed//8, exposed % 8])
    law = tickets(start(), 0, CANDIDATE)/(1 << 28)
    warm = np.array([bank[s, "initial", 0]["public_probe"]["deployed"] for s in SEEDS])
    p = warm[:, :, :8]+warm[:, :, 8:]
    require(p.shape == (len(SEEDS), 40, 8) and np.max(abs(p.sum(-1)-1)) < 1e-12, "warm public probe")
    return dict(warm=float(p[:, *truth].mean()), tilted=float(law[truth].mean()),
                tv=float(.5*np.abs(p-law).sum(-1).mean()))


def transfer(bank):
    record = load(HERE/"forecast.json")["cells"]
    cells, means, sums = {}, {}, {}
    n = len(SEEDS)*5
    visible = np.tile(TABLE[3:, 1:], (len(SEEDS), 1))
    total = (1 << 28)*K**2
    for arm in PROJECTED:
        means[arm] = []
        visits = {k: np.zeros(n, int) for k in ("complete", "passing")}
        for g in range(1, K+1):
            data = [bank[s, arm, g]["projection"] for s in SEEDS]
            scores = np.stack([evidence(row, g, arm) for row in data]).reshape(n, 8, 8)
            means[arm].append(float(np.mean([row["all"] for row in data])))
            for key in visits:
                visits[key] += np.array([row[key] for row in data]).reshape(n, 8).sum(1)
        if arm not in FORECAST_ARMS:
            continue
        obs = measurements(scores, visible, visits["complete"]/1080, visits["passing"]/1080)
        sums[arm] = int(np.take_along_axis(scores[:, 1:], visible[..., None], axis=2).sum())
        require(obs.shape == (n, 6) and ((obs >= 0) & (obs <= 1)).all(), "path statistics")
        checks = {}
        for metric, value in zip(NAMES, obs.mean(0).tolist(), strict=True):
            pred = record[arm][metric]
            checks[metric] = {"observed": value, "predicted": pred,
                              "pass": abs(pred-value) <= tolerance(n)}
        cells[arm] = {"size": n, "checks": checks, "tolerance": tolerance(n),
                      "pass": all(x["pass"] for x in checks.values())}
    gains = {}
    for a, b, threshold in (("shield", "joint", 8), ("shield", "repeat", 30),
                            ("reveal_gate", "iid_gate", 25)):
        diff = Q(sums[a]-sums[b], total*n*7)
        gains[f"{a}-{b}@mass"] = {"gain": float(diff), "minimum": threshold/100,
                                  "pass": diff >= Q(threshold, 100)}
    ok = (len(cells) == 13 and all(x["pass"] for x in cells.values())
          and all(x["pass"] for x in gains.values()))
    return {"cells": cells, "means": means, "gains": gains, "initial": initial_gap(bank), "pass": ok}


def trajectory(arm, bank):
    points = comparison.trajectory(design, bank, arm)
    if arm in ARMS and arm not in design.SFT:
        for g, point in enumerate(points[1:], 1):
            rows = [bank[s, arm, g]["training"] for s in SEEDS]
            point["training_context_truth"] = point.pop("training_selection")
            point.pop("training_retained", None)
            hits = sum(row["selected"]["tp"] for row in rows)
            kept = sum(row["selected"]["tp"]+row["selected"]["fp"] for row in rows)
            taught = sum(row["learned"] for row in rows)
            point["training_taught"] = taught/(len(rows)*900)
            point["training_evidence"] = sum(row["retained"] for row in rows)/(len(rows)*900)
            point["teaching_precision"] = sum(row["taught_valid"] for row in rows)/taught if taught else None
            point["training_true_pass"] = hits/(len(rows)*900)
            point["training_precision"] = hits/kept if kept else None
    return points


def discovery(bank, folder):
    counts, gains = [], []
    for seed in SEEDS:
        end = bank[seed, CANDIDATE, K]["rungs"]["all"]
        counts.append(round(end["certified"]*63))
        gains.append(difference(bank, seed, CANDIDATE, K, CANDIDATE, 0, "coverage"))
    comparisons = {}
    for name, a, b in (("separate", 25, 5), ("confirm", 4, 2), ("joint", 10, 4)):
        first, whole = [], []
        for seed in SEEDS:
            root = folder/str(seed)
            with np.load(root/"omission.npz", allow_pickle=False) as log:
                rows, labels = log["first"], log["target"]
                stress.check_labels(rows, labels)
                require(rows.shape == labels.shape == (63,) and (rows >= 3).all(), "unexposed operator")
            idx = (rows-3)*8
            values = []
            for peer in (CANDIDATE, name):
                scores = np.asarray(bank[seed, peer, K]["projection"]["scores"])
                p = scores[idx, labels]
                with np.load(root/f"{peer}_{K}.npz", allow_pickle=False) as f:
                    require(np.max(abs(f["aliases"][:, 0].sum(1)-p/(K*K*(1 << 28)))) < 1e-12,
                            "omitted ticket versus oracle")
                    values.append((Q(int(p.sum()), 63*K*K*(1 << 28)), exact_mean(f["p"], 1)))
            first.append(values[0][0]-values[1][0])
            whole.append(values[0][1]-values[1][1])
        for metric, changes, cutoff in (("first", first, a), ("exact@1", whole, b)):
            wins = sum(x > 0 for x in changes)
            comparisons[f"{CANDIDATE}-{name}@{metric}"] = {
                "metric": metric, "differences": list(map(float, changes)), "wins": wins,
                "mean": float(mean(changes)), "veto": True, "minimum": cutoff/100,
                "pass": mean(changes) >= Q(cutoff, 100) and wins >= 10}
    return {"certified": counts, "coverage_gain": float(mean(gains)), "comparisons": comparisons,
            "pass": all(row["pass"] for row in comparisons.values() if row["veto"])}


def diagnostics():
    """Nominal additional dense forwards per examiner replica, kept out of paid search."""
    n, k, a = len(SEEDS), K, len(ARMS)
    work = {"reference_kl": n*k*a*63*128*F, "valid_and_greedy": n*(k*a+1)*2*63*F,
            "public_probe": n*(k*a+1)*2*40*cost(1),
            "projection_probe": n*len(PROJECTED)*2*k*40*cost(1)}
    return {**work, "total": sum(work.values())}


def analyze(folder, *, training=None):
    training = producer.TRAINING if training is None else training
    bank = comparison.read(design, folder)
    count = recount(folder, bank, design)
    replayed = check.check(folder, bank)
    tests = comparison.family(design, bank)
    diag = {"pressure": stress.measure(folder, training), "projection": projection(bank), "transfer": transfer(bank),
            "calibration": comparison.calibration(design, bank), "sampling": sampling_audit(bank),
            "discovery": discovery(bank, folder)}
    diag["guards"] = comparison.vetoes(design, bank, diag["discovery"])
    passed = sum(x["pass"] for x in tests)
    return {**diag, "diagnostic_dense": diagnostics(), "recounted": count, "replayed": replayed, "contrasts": tests, "passed_of_145": passed,
            "numeric_gates": passed == FAMILY and all(d["pass"] for d in diag.values()),
            "trajectories": {arm: trajectory(arm, bank) for arm in ARMS+SEARCH}}
