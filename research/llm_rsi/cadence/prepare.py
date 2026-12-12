"""Validate the dense budget, exact semantic counts and first-position kernels."""

import numpy as np

from ..exploration.producer import Producer
from ..aliases.prepare import STAGE as BASE
from ..policy import BUDGET, S
from ..prepare import require
from ..records import digest, encode, load, validate
from . import design

STAGE = (*BASE, *(f"research/llm_rsi/cadence/{name}.py" for name in
                  ("__init__", "design", "task", "model", "sample", "train")))


def validate_work(row, last):
    arm = row["arm"]
    require(arm in design.ARMS, "unknown training arm")
    work = row["labels"], row["label_tokens"], row["checks"], row["grade_draws"]
    cost = row["cost"]
    require(cost["flops"] == BUDGET, "unmatched budget")
    if arm in design.SFT:
        require(work == (14560, 72800, 0, 0), "supervision budget")
        require(cost["forward"] == cost["backward"] == {"10": 14560}, "supervision cost")
        return last
    drop = 10 if arm in design.PROJECTED else 0
    n = 1170-drop
    forward = {str(k): 7200 for k in range(1, 11)}
    forward["10"] += 2*n+4*drop
    require(cost["forward"] == forward and cost["backward"] == {"10": n}, "dense work")
    require(work == (270-drop, 5*(270-drop), 7200, 0 if arm == "perfect" else 7200), "feedback work")
    require(row["calibration_rows"] == 4*drop and row["previous"] == last, "calibration or channel")
    require(row["scope"] == "first" and 0 <= row["selected_valid"] <= 900, "invalid training scope")
    for name, size in (("proposal", 7200), ("selected", 900)):
        counts = [row[name][k] for k in ("tp", "fp", "tn", "fn")]
        require(all(type(v) is int and v >= 0 for v in counts) and sum(counts) == size, "confusion counts")
    selected = row["selected"]
    require(row["learned"] == row["target_tokens"] == selected["tp"]+selected["fp"], "CE count")
    require(row["selected_valid"] == selected["tp"]+selected["fn"], "feedback count")
    return row["learned"]


def numeric_screen(path, projected=False):
    with np.load(path, allow_pickle=False) as weights:
        for key, tensor in weights.items():
            if key == "first":
                require(tensor.dtype == np.int64 and tensor.shape == (64, 8) and
                        (tensor >= 0).all() and tensor.max() <= (2**63-1)//160, "invalid first counts")
                require(not tensor[:24].any() and ((tensor[24:] > 0).all() if projected
                        else not tensor.any()), "invalid first-position control")
                continue
            dtype = np.float64 if key == "surface" else np.float32
            require(tensor.dtype == dtype and np.isfinite(tensor).all()
                    and np.max(np.abs(tensor)) < 1e3, "unsafe checkpoint magnitude")
        w = weights["embedding.weight"][:16].astype(float)
        scale = weights["norm.weight"].astype(float)
        offset = np.tile(weights["offset"].astype(float), (1, 2))
        surface = weights["surface"]
        require(surface.shape == (64, 8) and offset.shape == (64, 16), "checkpoint layout")
        require(not (surface[:24].any() or offset[:24].any()), "unexpected additive change")
        minimum = float(np.minimum(surface[24:], 1-surface[24:]).min()) if projected else None
        if projected:
            require(minimum > 1e-150, "alias precision")
        else:
            require(not (surface.any() or offset.any()), "changed control")
    # Large common logits can destroy small differences in fp32.
    absolute = np.sqrt(w.shape[-1])*np.linalg.norm(w*scale, axis=-1).max()+np.abs(offset).max()
    require(absolute < 1e3, "unsafe absolute logit")
    base = np.sqrt(w.shape[-1])*np.linalg.norm((w[:, None]-w[None])*scale, axis=-1)
    span = float((base[None]+offset[:, :, None]-offset[:, None, :]).max())
    # The two valid logits compete with the mean of fourteen others. See REVIEW.md.
    odds = []
    for state in range(8):
        outside = np.arange(16) % 8 != state
        mean_w = w[outside].mean(0)
        mean_b = offset[:, outside].mean(1)
        for token in (state, state+8):
            gap = np.sqrt(w.shape[-1])*np.linalg.norm((w[token]-mean_w)*scale)
            odds.append(gap+np.max(offset[:, token]-mean_b)-np.log(7))
    return span, float(max(odds)), minimum


class CalibratedProducer(Producer):
    def validate_seed(self, folder, seed):
        files = load(folder / f"manifest_{seed}.json")
        base = folder / str(seed)
        validate(base, files)
        warm = load(base/"warm.json")
        count = design.WARM*65
        require(warm["cost"] == {"flops": count*3*S, "forward": {"10": count}, "backward": {"10": count}}
                and (warm["labels"], warm["checks"], warm["grade_draws"]) == (count, 0, 0)
                and 3*count <= warm["label_tokens"] <= 5*count, "warm work")
        expected = {"warm.npz", "warm.json", "initial.npz"}
        bound, odds, _ = numeric_screen(base/"initial.npz")
        smallest = 1.
        for arm in self.ARMS:
            last = design.INITIAL_COUNT
            for g in range(1, self.K+1):
                expected.update({f"{arm}/model_{g}.npz", f"{arm}/examples_{g}.npz", f"{arm}/train_{g}.json"})
                span, pair, low = numeric_screen(base/arm/f"model_{g}.npz", arm in design.PROJECTED)
                if low is not None:
                    smallest = min(smallest, low)
                bound, odds = max(bound, span), max(odds, pair)
                row = load(base/arm/f"train_{g}.json")
                require((row["seed"], row["g"], row["arm"]) == (seed, g, arm), "cell identity")
                last = self.validate_work(row, last)
        require(files.keys() == expected, "training files")
        return {"hash": digest(encode(files)), "logit_range_bound": bound, "pair_log_odds": odds,
                "min_alias_mass": smallest}


producer = CalibratedProducer(design, 9, STAGE, validate_work)


if __name__ == "__main__":
    producer.train()
