"""Post-retirement resolution of a valid-sample diversity ratio and a retry crossover."""

import argparse
import json
from math import prod

import numpy as np

from ..records import HERE, load, sha
from .retries import compare, read


def zero_risk(mass, trials):
    """The ratio's denominator vanishes when every warm decision is incorrect."""
    if not (mass.ndim == 1 and len(mass) and np.all((mass > 0) & (mass < 1))
            and type(trials) is int and trials > 0):
        raise ValueError("invalid warm probabilities or count")
    return float(np.exp(trials*np.log1p(-mass).sum()))


def warm(name):
    root = HERE/name
    receipt = load(root/"results"/"receipt.json")
    training = root/"results"/"training.json"
    freeze = root/"results"/"freeze.json"
    train = load(training)
    summary = root/"results"/"summary.json"
    if (receipt["summary"] != sha(summary) or receipt["recheck"] != receipt["evaluation"]
            or receipt["access"] != sha(root/"access.jsonl") or receipt["binding"]["freeze"] != sha(freeze)
            or load(freeze)["training"] != sha(training)):
        raise ValueError("requires a retired ladder")
    folder, = (root/"artifacts").glob("c*/scored")
    rows = []
    seeds = train["config"]["seeds"]
    if len(set(seeds)) != len(seeds):
        raise ValueError("repeated seed")
    for seed in seeds:
        key = f"{seed}/initial.npz"
        if sha(folder/key) != receipt["files"][key]:
            raise ValueError("warm evidence changed")
        with np.load(folder/key, allow_pickle=False) as data:
            valid, p = data["valid"], data["p"]
            if p.shape != (63,) or valid.shape != (63, 128, 1+train["config"]["generations"]):
                raise ValueError("warm layout")
            rows.append(dict(seed=seed, successes=int(valid[:, :, 0].sum()), pool=int(valid.sum()),
                             zero=zero_risk(p, 128)))
    missing = [r["seed"] for r in rows if not r["successes"]]
    flags = load(summary)["guards"]["checks"]
    expected = {(s, g) for s in seeds for g in range(train["config"]["generations"]+1)}
    if len(flags) != len(expected) or {(r["seed"], r["g"]) for r in flags} != expected:
        raise ValueError("incomplete guard schedule")
    if any((r["ratios"]["unique"] is None) != (r["seed"] in missing) for r in flags):
        raise ValueError("undefined ratio disagrees with designated draws")
    return dict(summary_sha256=receipt["summary"], undefined=missing, rows=rows,
                expected=sum(r["zero"] for r in rows), any_probability=1-prod(1-r["zero"] for r in rows))


def retry(name, candidate, control):
    bank, summary = read(name, [candidate, control])
    x, y = bank[candidate].ravel(), bank[control].ravel()
    result = compare(x, y)
    tails = {a: {"below_1pct": int((p < .01).sum()), "fifth_percentile": float(np.quantile(p, .05))}
             for a, p in bank.items()}
    return dict(summary_sha256=summary, candidate=candidate, control=control,
                wins=int((x > y).sum()), pairs=len(x), tails=tails, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("signed", "temporal"))
    name = parser.parse_args().name
    a, b = ("signed", "uniform") if name == "signed" else ("early", "static")
    print(json.dumps({"warm": warm(name), "retry": retry(name, a, b)}, sort_keys=True, indent=2))
