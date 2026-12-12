"""Exact enumeration of the conditional valid-output laws on the retired eighth exam."""

import json
from pathlib import Path

import numpy as np

from ..records import load, sha


def distribution(weights):
    """All products in lexicographic bit order, one row per item."""
    p = np.asarray(weights, dtype=float)
    if (p.ndim != 3 or not 1 <= p.shape[1] <= 10 or p.shape[-1] != 2 or
            not np.isfinite(p).all() or (p <= 0).any()):
        raise ValueError("need positive valid-token pair masses")
    q = p/p.sum(-1, keepdims=True)
    law = np.ones((len(q), 1))
    for x in q.transpose(1, 0, 2):
        law = (law[:, :, None]*x[:, None, :]).reshape(len(q), -1)
    return law


def examine():
    root = Path(__file__).resolve().parent.parent/"aliases"
    receipt = load(root/"results/receipt.json")
    if sha(root/"results/summary.json") != receipt["summary"]:
        raise ValueError("retirement receipt")
    scored = root/"artifacts/c8/scored"
    out = []
    for g in range(1, 6):
        distance, kl, crossing = [], [], []
        for seed in range(701, 717):
            laws = {}
            for arm in ("keep", "raw"):
                name = f"{seed}/{arm}_{g}.npz"
                if sha(scored/name) != receipt["files"][name]:
                    raise ValueError("evidence hash")
                with np.load(scored/name, allow_pickle=False) as data:
                    laws[arm] = []
                    for j, length in enumerate((6, 8, 10)):
                        rows = slice(21*j, 21*j+21)
                        pairs = data["aliases"][rows, :length]
                        q = distribution(pairs)
                        if np.max(np.abs(q.sum(-1)-1)) > 1e-12:
                            raise ArithmeticError("total probability")
                        frac = 1/(q.shape[1]*(q*q).sum(-1))
                        if np.max(np.abs(frac-data["collision_fraction"][rows])) > 1e-12:
                            raise ArithmeticError("collision mismatch")
                        laws[arm].append(q)
            for x, y in zip(laws["keep"], laws["raw"], strict=True):
                tv = np.abs(x-y).sum(-1)/2
                distance.extend(tv)
                kl.extend((x*(np.log(x)-np.log(y))).sum(-1))
                crossing.extend(tv >= .5)
        out.append({"g": g, "mean_tv": float(np.mean(distance)), "median_tv": float(np.median(distance)),
                    "tv_at_least_half": int(sum(crossing)), "mean_kl_keep_to_raw": float(np.mean(kl))})
    return {"summary_sha256": receipt["summary"], "conditional_on": "valid", "steps": out}


if __name__ == "__main__":
    print(json.dumps(examine(), sort_keys=True, indent=2))
