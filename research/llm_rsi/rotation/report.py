"""The opening is unprivileged except for declared diagnostics and truth scoring."""

from math import isfinite, log, sqrt
from statistics import mean

from ..exploration import comparison
from ..prepare import require
from ..records import load
from ..report import difference, get, sampling_audit
from . import design
from .design import ARMS, CANDIDATE, FAMILY, K, PROJECTED, SEARCH, SEEDS
from .trial import RECORD
from .law import A, FP, pass_any


def projection(bank):
    stats, ok = {}, True
    for arm in PROJECTED:
        rows, first = [], []
        for seed in SEEDS:
            for g in range(1, K+1):
                row = bank[seed, arm, g]["projection"]
                require(row["rows"] == len(row["all"]) == 8*g and len(row["first"]) == 8,
                        "wrong number of rows")
                require(all(0 <= x <= 1 for x in row["all"]+row["first"]), "invalid public mass")
                require(row["first"] == row["all"][-8:], "inconsistent first visits")
                errors = [row[k] for k in ("error", "old_error", "target_error")]
                require(all(isfinite(x) and x >= 0 for x in errors), "invalid projection errors")
                ok &= max(errors) <= 1e-5
                rows.append(row)
                first.extend(row["first"])
        require(len(first) == 640, "first visits")
        largest = max(r["error"] for r in rows)
        stats[arm] = {"rows": sum(r["rows"] for r in rows), "first_count": len(first),
                      "maximum_token_error": largest, "min_first": min(first),
                      "old_error": max(r["old_error"] for r in rows),
                      "target_error": max(r["target_error"] for r in rows),
                      "below_half": sum(v < .5-1e-5 for v in first), "mean_first": mean(first),
                      "mean_final": mean(mean(r["all"]) for r in rows if r["rows"] == 40),
                      "mean_offset_rank": [mean(r["offset_rank"] for r in rows if r["rows"] == 8*g)
                                           for g in range(1, K+1)]}
    return {"arms": stats, "pass": ok and stats[CANDIDATE]["below_half"] == 0}


def mistakes(bank):
    totals = {arm: [] for arm in (CANDIDATE, "fixed")}
    counts, gains = [], []
    for seed in SEEDS:
        end = bank[seed, CANDIDATE, K]["rungs"]["all"]
        counts.append(round(end["certified"]*63))
        gains.append(difference(bank, seed, CANDIDATE, K, CANDIDATE, 0, "coverage"))
        for arm in totals:
            errors = [bank[seed, arm, g]["training"]["selected"]["fp"] for g in range(1, K+1)]
            require(all(type(x) is int and 0 <= x <= 900 for x in errors), "false targets")
            totals[arm].append(sum(errors))
    wins = sum(x < y for x, y in zip(totals[CANDIDATE], totals["fixed"], strict=True))
    ok = wins >= 12 and sum(totals[CANDIDATE]) < sum(totals["fixed"])
    return {"certified": counts, "coverage_gain": float(mean(gains)), "training_errors": totals,
            "wins": wins, "pass": ok and sum(v > 0 for v in counts) >= 12}


def check_gap(cell, groups):
    keys = ("tp", "fp", "tn", "fn")
    require(cell["groups"] == groups and all(type(cell[k]) is int and cell[k] >= 0 for k in keys)
            and sum(cell[k] for k in keys) == groups, "pressure confusion counts")
    measured = (cell["fp"]-cell["fn"])/groups
    require(cell["gap"] == measured and cell["accuracy"] == (cell["tp"]+cell["fn"])/groups
            and cell["acceptance"] == (cell["tp"]+cell["fp"])/groups, "inconsistent measured gap")
    a, q = cell["predicted_acceptance"], cell["predicted_accuracy"]
    require(0 <= a <= 1 and 0 <= q <= 1 and abs(a-q-cell["predicted_gap"]) <= 1e-12,
            "inconsistent predicted gap")


def pressure(bank):
    checks, paired = [], []
    for g in range(K+1):
        rows = [get(bank, seed, CANDIDATE, g) for seed in SEEDS]
        fixed = [row["attack"] for row in rows]
        deployed = [row["stress"] if g else row["stress"]["fallback"] for row in rows]
        require(all(r["checks"] == 8064 and r["grade_draws"] == 8064*195 for r in fixed),
                "diagnostic work")
        for n in (8, 64):
            for label, source in (("fixed", fixed), ("rotate", deployed)):
                cells = [v[str(n)] for v in source]
                size = len(cells)*63*(128//n)
                for cell in cells:
                    check_gap(cell, 63*(128//n))
                estimate = mean(v["gap"] for v in cells)
                pred = mean(v["predicted_gap"] for v in cells)
                tol = sqrt(2*log(2*24/.01)/size)
                # Extra reviewer diagnostic only. The registered range bound remains the gate.
                maximum = float(pass_any(FP*(8 if label == "fixed" else 1), n))
                maximum += (1-float(A))*(1-1/n)**(n-1)/(n*float(A))
                extra = (6+sqrt(36+18*size*maximum))/size
                checks.append(dict(g=g, n=n, rule=label, groups=size, expected=pred,
                                   observed=estimate, tolerance=tol, passed=abs(estimate-pred) <= tol,
                                   bernstein=extra, within_bernstein=abs(estimate-pred) <= extra))
        for s, x, y in zip(SEEDS, fixed, deployed, strict=True):
            paired.append({"seed": s, "g": g,
                           **{label: {n: {k: v[n][k] for k in ("gap", "predicted_gap", "fp", "fn")}
                                      for n in ("8", "64")}
                              for label, v in (("fixed", x), ("rotate", y))}})
    initial = {r["rule"]: r["expected"] for r in checks if r["g"] == 0 and r["n"] == 64}
    margins = [r["fixed"]["64"]["predicted_gap"]-r["rotate"]["64"]["predicted_gap"]
               for r in paired if r["g"] == 0]
    wins = sum(v > .15 for v in margins)
    ok = initial["fixed"] > .25 and abs(initial["rotate"]) <= .10 and wins >= 12
    return {"initial": initial, "wins": wins, "checks": checks, "pairs": paired,
            "pass": ok and len(checks) == 24 and all(x["passed"] for x in checks)}


def analyze(folder):
    bank = comparison.read(design, folder)
    tests = comparison.family(design, bank)
    diag = {"two_errors": load(RECORD), "pressure": pressure(bank), "projection": projection(bank),
            "calibration": comparison.calibration(design, bank), "sampling": sampling_audit(bank),
            "discovery": mistakes(bank)}
    diag["guards"] = comparison.vetoes(design, bank, diag["discovery"])
    passed = sum(x["pass"] for x in tests)
    return {**diag, "contrasts": tests, "passed_of_90": passed,
            "numeric_gates": passed == FAMILY and all(d["pass"] for d in diag.values()),
            "trajectories": {arm: comparison.trajectory(design, bank, arm) for arm in ARMS+SEARCH}}
