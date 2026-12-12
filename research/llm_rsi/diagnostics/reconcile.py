"""Supplement the retired sampling controls using saved arrays. No oracle or prompt reads."""

import argparse
from importlib import import_module
import json

import numpy as np

from ..aliases.recount import recount
from ..exploration.comparison import read
from ..ordering.check import path_mass, sampling_inputs, search_sampling
from ..prepare import require
from ..records import HERE, load, sha, validate
from ..report import sampling_audit

STUDIES = ("exploration", "hazard", "rotation", "aliases", "cadence", "conflict", "ordering")


def reconcile(name):
    root = HERE/name
    design = import_module(f"..{name}.design", __package__)
    path = root/"results"/"summary.json"
    receipt = load(root/"results"/"receipt.json")
    require(sha(path) == receipt["summary"] and receipt["evaluation"] == receipt["recheck"],
            "retired scoring and receipt required")
    folder, = (root/"artifacts").glob("c*/scored")
    validate(folder, receipt["files"])
    bank = read(design, folder)
    recount(folder, bank, design)
    for s in design.SEEDS:
        with np.load(folder/str(s)/"initial.npz", allow_pickle=False) as data:
            p = path_mass(data)
            sampling_inputs(bank[s, "initial", 0], p)
            search_sampling(bank, s, p, design.SEARCH, design.K)
        for arm in design.ARMS:
            for g in range(1, design.K+1):
                with np.load(folder/str(s)/f"{arm}_{g}.npz", allow_pickle=False) as data:
                    sampling_inputs(bank[s, arm, g], path_mass(data))
    stats = sampling_audit(bank)
    require(stats == load(path)["sampling"], "sampling verdict changed")
    return {"summary_sha256": receipt["summary"], "files": len(receipt["files"]),
            "decisions": len(bank)*63*128, "cells": len(bank), "sampling": stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", choices=STUDIES, nargs="+")
    names = parser.parse_args().names
    print(json.dumps({s: reconcile(s) for s in names}, indent=2, sort_keys=True))
