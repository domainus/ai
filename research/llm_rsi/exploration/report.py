"""Locked exposure, transfer and sustained-growth decisions."""

from fractions import Fraction
from statistics import mean

from ..metrics import paired
from ..report import difference, sampling_audit
from . import comparison, design, exposure
from .design import ARMS, CANDIDATE, FAMILY, K, SEARCH, SEEDS


def discovery(bank):
    counts, gains, zero, whole = [], [], [], []
    for seed in SEEDS:
        end = bank[seed, CANDIDATE, K]["rungs"]["all"]
        counts.append(round(end["certified"]*63))
        gains.append(difference(bank, seed, CANDIDATE, K, CANDIDATE, 0, "coverage"))
        zero.append(difference(bank, seed, CANDIDATE, K, "local0", K, "coverage"))
        whole.append(difference(bank, seed, CANDIDATE, K, "first50", K, "coverage"))
    enough = sum(c > 0 for c in counts)
    test = paired(zero)
    ok = enough >= 12 and test["wins"] >= 12 and mean(zero) >= Fraction(1, 10)
    return {"certified": counts, "seeds_with_discovery": enough, "coverage_gain": float(mean(gains)),
            "vs_local0": test, "vs_first50": paired(whole), "pass": ok}


def analyze(folder):
    bank = comparison.read(design, folder)
    tests = comparison.family(design, bank)
    diag = {"exposure": exposure.analyze(bank), "calibration": comparison.calibration(design, bank),
            "sampling": sampling_audit(bank), "discovery": discovery(bank)}
    diag["guards"] = comparison.vetoes(design, bank, diag["discovery"])
    passed = sum(x["pass"] for x in tests)
    return {**diag, "contrasts": tests, "passed_of_90": passed,
            "numeric_gates": passed == FAMILY and all(d["pass"] for d in diag.values()),
            "trajectories": {arm: comparison.trajectory(design, bank, arm) for arm in ARMS+SEARCH}}
