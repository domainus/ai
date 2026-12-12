"""Retired Cycle 16 only. Locate numerical exceptions without loading test labels or the key."""

from decimal import Decimal, localcontext
from itertools import accumulate
import json

import numpy as np

from ..records import HERE, digest, encode, load, sha


def reference(row, digit=None):
    """Re-evaluate a semantic pair and the sampling cut at 80 decimal digits."""
    with localcontext() as ctx:
        ctx.prec = 80
        w = [Decimal.from_float(float(x)).exp() for x in row]
        total = sum(w)
        best = max(a+b for a, b in zip(w[:8], w[8:], strict=True))
        odds = (best/(total-best)).ln()
        selected = None
        if digit is not None:
            threshold = Decimal.from_float(float(digit))*total
            selected = next(i for i, value in enumerate(accumulate(w)) if value > threshold)
        return odds, (total-best)/total, selected


def classify(logits, active, digits=None, tokens=None, valid=None):
    if (logits.shape != active.shape+(16,) or not np.isfinite(logits).all()
            or active.dtype != bool or not active.any()):
        raise ValueError("position layout")
    z = logits.reshape(-1, 16)
    pairs = np.logaddexp(z[:, :8], z[:, 8:])
    best = np.max(pairs, axis=1)
    pairs[np.arange(len(z)), pairs.argmax(1)] = -np.inf
    odds = best-np.logaddexp.reduce(pairs, axis=1)
    near = np.flatnonzero(odds >= 30-1e-10)
    worst = odds.argmax()
    value, residual, _ = reference(z[worst])
    if abs(float(value)-odds[worst]) > 1e-12:
        raise ValueError("maximum disagrees")
    flagged = np.zeros(len(z), bool)
    replayed = 0
    for i in near:
        high, _, choice = reference(z[i], None if digits is None else digits.flat[i])
        flagged[i] = high >= 30
        if choice is not None:
            if choice != tokens.flat[i]:
                raise ValueError("high precision draw differs")
            replayed += 1
    flagged = flagged.reshape(active.shape)
    result = dict(positions=z.shape[0], active=int(active.sum()), maximum=str(value),
                  residual=str(residual), peak_active=bool(active.flat[worst]),
                  exceptions=int(flagged.sum()), active_exceptions=int((flagged & active).sum()),
                  by_position=flagged.reshape(-1, 10).sum(0).tolist())
    if digits is not None:
        hit = (flagged & active).any(-1)
        result.update(replayed=replayed, affected_rollouts=int(hit.sum()),
                      affected_prompts=int(hit.any(1).sum()), valid_rollouts=int((hit & valid).sum()))
    return result


def locate(seed, logits, sample):
    # Captured calls are chunk-major, then token-major. Verify against all archived draws.
    batches = (16, 10, 504)
    x = logits[:80640].reshape(*batches, 16).transpose(0, 2, 1, 3).reshape(63, 128, 10, 16)
    key = int(digest(encode(("c16-deploy", seed, 0))), 16)
    digits = np.random.Generator(np.random.PCG64(key)).random(batches)
    digits = digits.transpose(0, 2, 1).reshape(63, 128, 10)
    tok = sample["tokens"]
    lp = np.take_along_axis(x, tok[..., None], axis=-1)[..., 0]-np.logaddexp.reduce(x, axis=-1)
    ref, greedy = logits[80640:].reshape(2, 10, 63, 16).transpose(0, 2, 1, 3)
    if (np.max(abs(lp-sample["logp"])) > 1e-12 or not np.array_equal(ref, sample["path_logits"])
            or not np.array_equal(greedy.argmax(-1), sample["greedy_tokens"])):
        raise ValueError("wrong capture order")
    mask = np.arange(10) < np.repeat([6, 8, 10], 21)[:, None]
    return dict(rollout=classify(x, np.broadcast_to(mask[:, None], tok.shape), digits, tok, sample["valid"]),
                reference=classify(ref, mask), greedy=classify(greedy, mask))


def audit():
    root = HERE/"censored"
    results = root/"results"
    receipt = load(results/"receipt.json")
    if (receipt["evaluation"] != receipt["recheck"] or receipt["summary"] != sha(results/"summary.json")
            or receipt["access"] != sha(root/"access.jsonl")
            or receipt["binding"]["freeze"] != sha(results/"freeze.json")
            or load(results/"freeze.json")["training"] != sha(results/"training.json")):
        raise ValueError("require completed replication")
    summary = load(results/"summary.json")
    if summary["promotion_eligible"] or summary["preflight_pass"]:
        raise ValueError("diagnostic-only study")
    rows = []
    for cell in summary["position_diagnostics"]:
        seed, arm, g = (cell[name] for name in ("seed", "arm", "g"))
        paths = []
        for prefix in ("numeric_", ""):
            rel = f"{seed}/{prefix}{arm}_{g}.npz"
            path = root/"artifacts/c16/scored"/rel
            if sha(path) != receipt["files"][rel]:
                raise ValueError("archived evidence changed")
            paths.append(path)
        with np.load(paths[0], allow_pickle=False) as aux, np.load(paths[1], allow_pickle=False) as sample:
            data = locate(seed, aux["logits"], sample)
        if abs(max(float(row["maximum"]) for row in data.values())-cell["max_odds_log"]) > 1e-12:
            raise ValueError("reported maximum disagrees")
        rows.append(dict(seed=seed, arm=arm, visit=g, paths=data))
    gaps = []
    for row in summary["guards"]["checks"]:
        for width, expected, observed in zip((8, 64), row["gaps"], row["sample_gaps"], strict=True):
            if abs(observed) > .1:
                gaps.append(dict(seed=row["seed"], visit=row["g"], width=width, expected=expected, observed=observed))
    return dict(summary_sha256=receipt["summary"], positions=rows, sample_gap_exceptions=gaps)


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False))
