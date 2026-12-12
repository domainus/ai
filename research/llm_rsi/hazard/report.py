"""The opening is unprivileged except for declared diagnostics and truth scoring."""

from fractions import Fraction
from math import isfinite
from statistics import mean

from ..exploration import comparison
from ..metrics import paired
from ..prepare import require
from ..records import load
from ..report import difference, sampling_audit
from . import design
from .design import ARMS, CANDIDATE, FAMILY, K, PROJECTED, SEARCH, SEEDS
from .first_change import RECORD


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


def discovery(bank):
    counts, gains, peer = [], [], []
    for seed in SEEDS:
        end = bank[seed, CANDIDATE, K]["rungs"]["all"]
        counts.append(round(end["certified"]*63))
        gains.append(difference(bank, seed, CANDIDATE, K, CANDIDATE, 0, "coverage"))
        peer.append(difference(bank, seed, CANDIDATE, K, "gradient", K, "coverage"))
    enough = sum(c > 0 for c in counts)
    test = paired(peer)
    ok = enough >= 12 and test["wins"] >= 12 and mean(peer) >= Fraction(1, 4)
    return {"certified": counts, "seeds_with_discovery": enough, "coverage_gain": float(mean(gains)),
            "vs_gradient": test, "pass": ok}


def analyze(folder):
    bank = comparison.read(design, folder)
    tests = comparison.family(design, bank)
    diag = {"first_change": load(RECORD), "projection": projection(bank),
            "calibration": comparison.calibration(design, bank), "sampling": sampling_audit(bank),
            "discovery": discovery(bank)}
    diag["guards"] = comparison.vetoes(design, bank, diag["discovery"])
    passed = sum(x["pass"] for x in tests)
    return {**diag, "contrasts": tests, "passed_of_90": passed,
            "numeric_gates": passed == FAMILY and all(d["pass"] for d in diag.values()),
            "trajectories": {arm: comparison.trajectory(design, bank, arm) for arm in ARMS+SEARCH}}
