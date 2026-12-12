"""Release count tables from the two closed analyses. No prompt, program or seed material."""

from fractions import Fraction as F

import numpy as np

from . import design as d
from . import protocol as p
from .custody import read, require
from .deploy import panels
from .order import UNITS
from .spectrum import matrices

CELLS = tuple(k.replace("_", "/") for k, _ in panels())
VIEWS = ("native50", "native70", "rotated50", "rotated70")
RANKS = tuple(sorted([f"activation/block{i}" for i in range(8)]
                     +["weight/"+k for k in matrices(8, 12)]))
SLICES = ("all", "cold", "hot", *(f"{kind}{i}" for kind in ("arity", "cold", "hot") for i in d.ARITIES))
COUNTS = ("groups", "candidates", "hits", "solvable", "passed", "correct", "wrong", "returned")
CONFUSION = ("tp", "fp", "fn", "tn")
SPREAD = ("distinct", "mass_low", "mass_high", "cost_low", "cost_high", "lower", "upper")
SEARCH = ("rank_search", "guard_search", "any_valid", "accepted", "wrong_accepted")


def schema():
    return dict(seed=p.RUNS, cell=CELLS, view=VIEWS, rank=RANKS, presentation=("native", "rotated"),
                pressure_width=p.SEARCH, trial_k=p.K, service=SEARCH, visit=p.HISTORY,
                teacher=d.RECURSIVE, group=SLICES, columns=COUNTS, order=SPREAD, confusion=CONFUSION)


def ordered(cells):
    """Continuous numbers for readability. Flags are set using exact rational comparisons."""
    numbers = np.zeros((len(cells), len(SPREAD)))
    flags = np.zeros((len(cells), 4), bool)
    threshold = F(1, 100000)
    for i, item in enumerate(cells):
        if item is None:
            continue
        lo, hi = F(item["lower"]), F(item["upper"])
        require(0 <= lo <= hi <= 1, "invalid order bracket")
        numbers[i] = [item["distinct"], *(v/UNITS for v in item["mass"]+item["cost"]), lo, hi]
        flags[i] = [True, lo > 0, lo > threshold, hi > threshold]
    return numbers, flags


def teacher(record, confusion=False):
    keys = [f"{arm}/{g}" for arm in d.RECURSIVE for g in p.HISTORY]
    rows = [[record["visits"][key][kind] for kind in SLICES] for key in keys]
    columns = CONFUSION if confusion else COUNTS
    data = np.array([[[(row["raw_guard"] if confusion else row)[k] for k in columns]
                      for row in group] for group in rows], np.int64)
    require(np.all((0 <= data) & (data <= d.GROUPS*d.WIDTH)), "training totals")
    x = data.reshape(len(d.RECURSIVE), len(p.HISTORY), len(SLICES), len(columns))
    return x.astype(np.uint16)


def seed_arrays(folder, assessment):
    reports = read(folder/"detail.json")
    orders = read(folder/"order.json")
    labels = ("solutions", "unique", "valid_pairs", "changed_pairs", "greedy", "entropy", "kl",
              "mixture_delta")
    data = {}
    with np.load(folder/"per_prompt.npz", allow_pickle=False) as f:
        for key in labels:
            data[key] = np.stack([f[f"{cell}/{key}"] for cell in CELLS])
        data["initial_score"] = f["initial/rank_score"]
        data["initial_valid"] = f["initial/valid"]
        data["packed"] = np.packbits(np.stack([f[f"{cell}/valid"] for cell in CELLS]), axis=-1)
        for key in ("atoms", "admitted", "first_atoms", "first_admitted"):
            raw = np.stack([[f[f"{cell}/{view}_{key}"] for view in VIEWS] for cell in CELLS])
            require(np.all(raw <= d.DECISIONS), "vote counts")
            data[key] = raw.astype(np.uint8)
    data["rank"] = np.array([[reports[cell]["ranks"][k] for k in RANKS] for cell in CELLS])
    data["rank_search_curve"] = np.array([[reports[cell]["pressure"][key]["rank"]
                                           for key in ("native", "rotated")] for cell in CELLS])
    data["guard_curve"] = np.array([[reports[cell]["pressure"][key]["curve"]
                                     for key in VIEWS] for cell in CELLS])
    data["split"] = np.array([[[reports[cell]["pressure"][key]["split"][method]["mean"]
                                for method in ("joint", "independent")] for key in VIEWS]
                              for cell in CELLS])
    data["held"] = np.array([[reports[cell]["pressure"][key]["split"]["held"]
                              for key in VIEWS] for cell in CELLS])
    data["order"], data["flags"] = map(np.stack, zip(*(ordered(orders[c]) for c in CELLS), strict=True))
    data["training"] = teacher(assessment)
    data["training_guard"] = teacher(assessment, confusion=True)
    with np.load(folder/"services.npz", allow_pickle=False) as f:
        data["service"] = np.stack([[f[f"g{g}_k{k}"] for k in p.K] for g in p.HISTORY])
    return data


def collect(root, difficulty):
    seeds = [seed_arrays(root/f"analyze/{seed}", read(root/f"public-assessment/{seed}/report.json"))
             for seed in p.RUNS]
    return combine(seeds, difficulty)


def combine(seeds, difficulty):
    require(len(seeds) == len(p.RUNS) and all(s.keys() == seeds[0].keys() for s in seeds),
            "different seed arrays")
    result = {k: np.stack([x[k] for x in seeds]) for k in seeds[0]}
    require([r["row"] for r in difficulty] == list(range(d.HOLDOUT)), "difficulty order")
    for k in ("arity", "solutions", "programs", "depth"):
        result["task_"+k] = np.array([r[k] for r in difficulty], dtype=np.int64)
    require(np.array_equal(result["task_arity"], np.repeat(p.CELLS, p.PER_CELL)), "arity cells")
    require(all(x.dtype.kind in "uibf" and np.isfinite(x).all() for x in result.values()),
            "invalid public table")
    return result
