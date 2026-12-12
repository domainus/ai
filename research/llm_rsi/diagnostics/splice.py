"""Two-block decompositions on retired paths. No prompt, model or grader access."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..records import load, sha


def blocks(aliases, joint):
    """Collapse aliases on the one valid path and split at the first transition."""
    if aliases.shape != (63, 10, 2) or not np.all((0 <= aliases) & (aliases <= 1)):
        raise ValueError("wrong path layout")
    active = np.arange(10) < np.repeat((6, 8, 10), 21)[:, None]
    outcome = np.where(active, aliases.sum(-1), 1.)
    if not np.array_equal(outcome.prod(-1), joint) or np.any(outcome > 1+1e-14):
        raise ValueError("alias products disagree")
    return np.stack((outcome[:, 0], outcome[:, 1:].prod(-1)))


def contrast(new, old, k):
    def score(x, y):
        return -np.expm1(k*np.log1p(-x*y))

    aa = score(*new)
    ab, ba = score(new[0], old[1]), score(old[0], new[1])
    bb = score(*old)
    start = ((ab-bb)+(aa-ba))/2
    rest = ((ba-bb)+(aa-ab))/2
    if not np.allclose(aa-bb, start+rest, atol=1e-14, rtol=0):
        raise ArithmeticError("decomposition residual")
    return {"old": float(bb.mean()), "new": float(aa.mean()), "net": float((aa-bb).mean()),
            "first_alone": float((ab-bb).mean()), "later_alone": float((ba-bb).mean()),
            "first_average": float(start.mean()), "later_average": float(rest.mean()),
            "first_positive": int((start.mean(axis=-1) > 0).sum()),
            "later_positive": int((rest.mean(axis=-1) > 0).sum())}


def study(folder, candidate, controls):
    if not all(q.isidentifier() for q in (folder, candidate, *controls)):
        raise ValueError("invalid identifier")
    here = Path(__file__).resolve().parent.parent/folder
    receipt, train = (load(here/"results"/(k+".json")) for k in ("receipt", "training"))
    if receipt["recheck"] != receipt["evaluation"] or sha(here/"results/summary.json") != receipt["summary"]:
        raise ValueError("requires a complete retired exam")
    root, = (here/"artifacts").glob("c*/scored")
    seeds, final = train["config"]["seeds"], train["config"]["generations"]
    bank = {}

    def read(arm, g):
        key = arm, g
        if key not in bank:
            samples = []
            for s in seeds:
                name = f"{s}/{arm}_{g}.npz" if g else f"{s}/initial.npz"
                if sha(root/name) != receipt["files"].get(name):
                    raise ValueError("evidence file changed")
                with np.load(root/name, allow_pickle=False) as data:
                    samples.append(blocks(data["aliases"], data["p"]))
            bank[key] = np.stack(samples, axis=1)
        return bank[key]

    comparisons = [(f"change_{g}", read(candidate, g), read(candidate, g-1)) for g in range(1, final+1)]
    comparisons.extend((arm, read(candidate, final), read(arm, final)) for arm in controls)
    comparisons.append(("warm", read(candidate, final), read(candidate, 0)))
    return {"summary_sha256": receipt["summary"], "candidate": candidate,
            "contrasts": {name: {str(k): contrast(new, old, k) for k in (1, 64)}
                          for name, new, old in comparisons}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder")
    cli.add_argument("candidate")
    cli.add_argument("controls", nargs="+")
    args = cli.parse_args()
    print(json.dumps(study(args.folder, args.candidate, args.controls), sort_keys=True, indent=2))
