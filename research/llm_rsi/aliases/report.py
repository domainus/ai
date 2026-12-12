"""Measure the conditional alias moment and check paired semantic invariance."""

from itertools import combinations
from math import isfinite, log, sqrt
from statistics import mean

import numpy as np

from ..exploration import comparison
from ..metrics import covered
from ..prepare import require
from ..records import load
from ..report import difference, sampling_audit
from . import design
from .design import ARMS, CANDIDATE, FAMILY, K, MATCHED, PROJECTED, SEARCH, SEEDS
from .recount import recount
from .trial import RECORD


def projection(bank):
    stats, ok = {}, True
    for arm in PROJECTED:
        rows = [bank[s, arm, g]["projection"] for g in range(1, K+1) for s in SEEDS]
        for r in rows:
            require(r["rows"] == 40 and all(len(r[k]) == 40 and all(0 <= x <= 1 for x in r[k])
                    for k in ("all", "multiplier", "H", "initial_H")), "public mass or moment")
            errors = [r[k] for k in ("error", "old_error", "target_error")]
            require(all(isfinite(x) and x >= 0 for x in errors), "invalid projection errors")
            ok &= max(errors) <= 1e-5
        stats[arm] = {"rows": sum(r["rows"] for r in rows), **{
            k: max(r[k] for r in rows) for k in ("error", "old_error", "target_error")}}
        for k in ("offset_rank", "surface_rank", "all"):
            stats[arm][k] = [float(np.mean([bank[s, arm, g]["projection"][k] for s in SEEDS]))
                             for g in range(1, K+1)]
    return {"arms": stats, "pass": ok}


def moments(bank):
    count = len(SEEDS)*40
    tol = sqrt(log(2*10/.01)/(2*count))+1e-8
    checks, last, valid, drift = [], {}, True, 0.
    initial = None
    for arm in MATCHED:
        expected = previous = None
        for g in range(1, K+1):
            rows = [bank[s, arm, g]["projection"] for s in SEEDS]
            start = np.array([r["initial_H"] for r in rows], dtype=float)
            if expected is None:
                if initial is None:
                    initial = start
                require(np.array_equal(initial, start), "different initial alias moment")
                expected = start.copy()
            else:
                require(np.array_equal(previous, start), "broken alias trajectory")
            previous = np.array([r["H"] for r in rows])
            multipliers = np.array([r["multiplier"] for r in rows])
            expected *= multipliers
            actual = float(previous.mean())
            delta = actual-float(expected.mean())
            if arm == CANDIDATE:
                drift += max(r["alias_change"] for r in rows)
                valid &= bool((multipliers == 1).all() and abs(delta) <= 2e-12)
            else:
                valid &= abs(delta) <= tol
            checks.append({"arm": arm, "g": g, "expected": float(expected.mean()),
                           "observed": actual, "error": delta})
            last[arm] = actual
    gain = last[CANDIDATE]-last["raw"]
    return {"checks": checks, "tolerance": tol, "count": count, "gain": gain, "drift_bound": drift,
            "pass": valid and drift <= 1e-12 and gain >= .12 and last["raw"] < last["half"]}


def equality(folder, bank):
    err = 0.
    changes = checked = 0
    for seed in SEEDS:
        for g in range(1, K+1):
            pairs = []
            for arm in MATCHED:
                with np.load(folder/str(seed)/f"{arm}_{g}.npz", allow_pickle=False) as f:
                    p, hits = f["p"], f["coverage"]
                require(p.shape == hits.shape == (63,) and np.all((0 < p) & (p < 1)) and
                        np.array_equal(hits, covered(p)), "invalid path evidence")
                require(bank[seed, arm, g]["rungs"]["all"]["coverage"] == float(hits.mean()),
                        "coverage disagreement")
                require(bank[seed, arm, g]["rungs"]["all"]["numerators"]["coverage"] == int(hits.sum()),
                        "coverage numerator")
                pairs.append((p, hits))
            for (p, hits), (base, orig) in combinations(pairs, 2):
                changes += int((hits != orig).sum())
                checked += p.size
                err = max(err, float(np.max(np.abs(p-base))))
    return {"checked": checked, "changed_coverage": changes, "max_error": err,
            "pass": changes == 0 and err <= 1e-8}


def discovery(bank):
    counts, gains, effects = [], [], []
    for seed in SEEDS:
        end = bank[seed, CANDIDATE, K]["rungs"]["all"]
        counts.append(round(end["certified"]*63))
        gains.append(difference(bank, seed, CANDIDATE, K, CANDIDATE, 0, "coverage"))
        peer = bank[seed, "raw", K]["rungs"]["all"]
        effects.append(end["collision_fraction"]-peer["collision_fraction"])
    wins = sum(x > 0 for x in effects)
    return {"certified": counts, "coverage_gain": float(mean(gains)), "collision_effects": effects,
            "mean": mean(effects), "wins": wins, "pass": mean(effects) >= .15 and wins >= 12}


def analyze(folder):
    bank = comparison.read(design, folder)
    count = recount(folder, bank, design)
    tests = comparison.family(design, bank)
    diag = {"trial": load(RECORD), "projection": projection(bank), "moments": moments(bank),
            "equality": equality(folder, bank), "calibration": comparison.calibration(design, bank),
            "sampling": sampling_audit(bank), "discovery": discovery(bank)}
    diag["guards"] = comparison.vetoes(design, bank, diag["discovery"])
    passed = sum(x["pass"] for x in tests)
    return {**diag, "recounted": count, "contrasts": tests, "passed_of_90": passed,
            "numeric_gates": passed == FAMILY and all(d["pass"] for d in diag.values()),
            "trajectories": {arm: comparison.trajectory(design, bank, arm) for arm in ARMS+SEARCH}}
