"""Diagnostic-only opening after the all-position sufficient screen failed."""

from contextlib import contextmanager

import numpy as np
import torch

from ..prepare import require
from ..records import save
from .audit import odds_screen
from .design import PROJECTED

# Exactly the public checkpoints where the three-tilt upper bound reached 30.
FLAGGED = ((1509, "static", 6), (1511, "frozen", 6), (1515, "frozen", 6))
TRAINING = "52f088ec649ca670b5958b351fa00ab5fc0912122dab86e5efd3baaac8f21520"
ROLLOUTS = 63*128*10
POSITIONS = ROLLOUTS+2*63*10


def witness(w, norm, bias):
    """Largest attained log odds along a finite set of ideal RMS-ball directions."""
    scaled = w[:16].astype(float)*norm.astype(float)
    b = np.tile(bias.astype(float), (1, 2))
    values = []
    for token in range(16):
        outside = np.arange(16) % 8 != token % 8
        d = scaled[token]-scaled[outside].mean(0)
        u = np.sqrt(len(d))*d/max(1e-15, np.linalg.norm(d))
        z = scaled @ u+b
        odds = np.logaddexp(z[:, token], z[:, token ^ 8])-np.logaddexp.reduce(z[:, outside], axis=1)
        values.append(float(odds.max()))
    return max(values)


def preflight(producer, upper, first):
    """Identify every failed bound. At position one the body has zero offset or is overridden."""
    failed, seen = [], []
    maximum, first_bound = 0., first["odds"]
    for s in producer.SEEDS:
        root = producer.TRAINING/str(s)
        arms = [("initial", 0)] + [(arm, g) for arm in producer.ARMS for g in range(1, producer.K+1)]
        for arm, g in arms:
            path = root/arm/f"model_{g}.npz" if g else root/"initial.npz"
            with np.load(path, allow_pickle=False) as f:
                w, norm, bias = f["embedding.weight"], f["norm.weight"], f["offset"]
                require(not bias[:24].any() and (arm in PROJECTED or not bias.any()), "active offsets")
                u = odds_screen(w, norm, bias)
                if u >= 30:
                    failed.append((s, arm, g))
                    seen.append(witness(w, norm, bias))
                maximum = max(maximum, u)
                first_u = odds_screen(w, norm, bias[:24]) if arm in PROJECTED else u
                first_bound = max(first_bound, first_u)
    require(set(failed) == set(FLAGGED) and len(failed) == len(FLAGGED)
            and maximum == upper and 30 <= maximum < 32 and first_bound < 30,
            "outside diagnostic scope")
    require(tuple(failed) == FLAGGED and sum(v >= 30 for v in seen) >= 2, "ball witnesses")
    return {"ball_witnesses": seen, "flagged": [list(k) for k in FLAGGED], "first_pair_bound": first_bound,
            "position_screen_pass": False, "promotion_eligible": False}


def check_lock(lock):
    risk = lock.get("diagnostic_only")
    require(lock.get("training") == TRAINING and type(risk) is dict and risk.get("promotion_eligible") is False
            and risk.get("position_screen_pass") is False
            and len(risk.get("ball_witnesses", [])) == len(FLAGGED)
            and sum(v >= 30 for v in risk["ball_witnesses"]) >= 2
            and risk.get("flagged") == [list(k) for k in FLAGGED]
            and 0 <= risk["first_pair_bound"] < 30 and 30 <= lock["pair_log_odds"] < 32
            and 0 <= lock["logit_range_bound"] < 55, "invalid diagnostic lock")


def name(arm, g):
    return f"numeric_{arm}_{g}.npz"


@contextmanager
def capture(net, out, seed, arm, g):
    """Passive tap of the existing rollout, reference-path and greedy calls."""
    if (seed, arm, g) not in FLAGGED:
        yield
        return
    values = []

    def tap(_layer, _args, result):
        values.append(result[:, -1, :16].detach().double().numpy().copy())

    hook = net.register_forward_hook(tap)
    try:
        yield
    finally:
        hook.remove()
    save(out/name(arm, g), logits=np.concatenate(values))


def measure(logits, reference):
    require(logits.shape == (POSITIONS, 16) and logits.dtype == np.float64 and
            np.isfinite(logits).all(), "diagnostic position count")
    require(reference.shape == (63, 10, 16) and
            np.array_equal(logits[ROLLOUTS:ROLLOUTS+630], reference.transpose(1, 0, 2).reshape(-1, 16)),
            "reference path disagreement")
    x = torch.from_numpy(logits)
    highest = 0.
    for p in (x.softmax(1), x.log_softmax(1).exp()):
        pairs = p[:, :8]+p[:, 8:]
        require(bool((p > 0).all() and (pairs < 1).all()), "rounded semantic saturation")
        highest = max(highest, float(pairs.max()))
    z = np.logaddexp(logits[:, :8], logits[:, 8:])
    i = z.argmax(1)
    best = z[np.arange(len(z)), i]
    z[np.arange(len(z)), i] = -np.inf
    maximum = float((best-np.logaddexp.reduce(z, axis=1)).max())
    return {"positions": len(logits), "max_odds_log": maximum, "largest_mass": highest,
            "below_30": maximum < 30}


def annotate(result, folder):
    record = []
    for seed, arm, g in FLAGGED:
        root = folder/str(seed)
        with np.load(root/name(arm, g), allow_pickle=False) as extra, \
                np.load(root/f"{arm}_{g}.npz", allow_pickle=False) as data:
            item = measure(extra["logits"], data["path_logits"])
        record.append(dict(seed=seed, arm=arm, g=g, **item))
    return {**result, "position_diagnostics": record, "promotion_eligible": False,
            "preflight_pass": False, "outcome_gates_only": result["numeric_gates"], "numeric_gates": False}
