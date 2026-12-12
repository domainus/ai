"""Bind the complete projection, including calibration work and residual range."""

import numpy as np

from ..exploration.producer import Producer
from ..isolation import PUBLIC
from ..policy import BUDGET, S
from ..prepare import require
from ..records import digest, encode, load, validate
from . import design

STAGE = (*PUBLIC, "research/llm_rsi/metrics.py",
         *(f"research/llm_rsi/admission/{name}.py" for name in ("__init__", "public", "law")),
         *(f"research/llm_rsi/dependence/{name}.py" for name in ("__init__", "design", "moments", "panels")),
         *(f"research/llm_rsi/exploration/{name}.py" for name in ("__init__", "design", "task", "sample")),
         *(f"research/llm_rsi/hazard/{name}.py" for name in ("__init__", "design", "task", "model", "sample", "train")))


def validate_work(row, last):
    arm, g = row["arm"], row["g"]
    work = row["labels"], row["label_tokens"], row["checks"], row["grade_draws"]
    cost = row["cost"]
    require(cost["flops"] == BUDGET, "unmatched budget")
    if arm in design.SFT:
        require(work == (14560, 72800, 0, 0), "supervision budget")
        require(cost["forward"] == cost["backward"] == {"10": 14560}, "supervision cost")
        return last
    drop = 2*g if arm in design.PROJECTED else 0
    n = 1170-drop
    forward = {str(k): 7200 for k in range(1, 11)}
    forward["10"] += 2*n+4*drop
    require(cost["forward"] == forward and cost["backward"] == {"10": n}, "dense work")
    require(work == (270-drop, 5*(270-drop), 7200, 0 if arm == "perfect" else 1404000), "feedback work")
    require(row["calibration_rows"] == 4*drop and row["previous"] == last, "calibration or channel")
    require(row["scope"] == "first" and 0 <= row["selected_valid"] <= 900, "invalid training scope")
    for name, size in (("proposal", 7200), ("selected", 900)):
        counts = [row[name][k] for k in ("tp", "fp", "tn", "fn")]
        require(all(type(v) is int and v >= 0 for v in counts) and sum(counts) == size, "confusion counts")
    selected = row["selected"]
    require(row["learned"] == row["target_tokens"] == selected["tp"]+selected["fp"], "CE count")
    require(row["selected_valid"] == selected["tp"]+selected["fn"], "feedback count")
    return row["selected_valid"]


def numeric_screen(path, exposed=0):
    with np.load(path, allow_pickle=False) as weights:
        for tensor in weights.values():
            require(tensor.dtype == np.float32 and np.isfinite(tensor).all()
                    and np.max(np.abs(tensor)) < 1e3, "unsafe checkpoint magnitude")
        w = weights["embedding.weight"][:16].astype(float)
        scale = weights["norm.weight"].astype(float)
        offset = weights["offset"].astype(float)
    # Large common logits can destroy small differences in fp32.
    absolute = np.sqrt(w.shape[-1])*np.linalg.norm(w*scale, axis=-1).max()+np.abs(offset).max()
    require(absolute < 1e3, "unsafe absolute logit")
    base = np.sqrt(w.shape[-1])*np.linalg.norm((w[:, None]-w[None])*scale, axis=-1)
    require(np.isfinite(offset).all() and (offset[:24] == 0).all() and
            (offset[24+8*exposed:] == 0).all(), "offset on an unexposed or control row")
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
    return span, float(max(odds))


class CalibratedProducer(Producer):
    def validate_seed(self, folder, seed):
        files = load(folder / f"manifest_{seed}.json")
        base = folder / str(seed)
        validate(base, files)
        require(load(base/"warm.json")["cost"]["flops"] == design.WARM*65*3*S, "warm cost")
        expected = {"warm.npz", "warm.json", "initial.npz"}
        bound, odds = numeric_screen(base/"initial.npz")
        for arm in self.ARMS:
            last = design.INITIAL_COUNT
            for g in range(1, self.K+1):
                expected.update({f"{arm}/model_{g}.npz", f"{arm}/examples_{g}.npz", f"{arm}/train_{g}.json"})
                span, pair = numeric_screen(base/arm/f"model_{g}.npz", g if arm in design.PROJECTED else 0)
                bound, odds = max(bound, span), max(odds, pair)
                row = load(base/arm/f"train_{g}.json")
                require((row["seed"], row["g"], row["arm"]) == (seed, g, arm), "cell identity")
                last = self.validate_work(row, last)
        require(files.keys() == expected, "training files")
        return {"hash": digest(encode(files)), "logit_range_bound": bound, "pair_log_odds": odds}


producer = CalibratedProducer(design, 6, STAGE, validate_work)


if __name__ == "__main__":
    producer.train()
