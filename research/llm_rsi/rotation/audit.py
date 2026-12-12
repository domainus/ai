"""Independent reconstruction from the public training records, never from exam prompts."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context

import numpy as np
import torch

from ..dependence.panels import CUTS, GOOD, TICKS, counts
from ..metrics import grade_counts, spectrum
from ..policy import Meter, deterministic, rng
from ..prepare import require
from ..records import load
from .design import ARMS, K, PROJECTED, SEEDS, SFT
from ..hazard.model import Transformer, restore
from ..hazard.sample import propose
from ..hazard.task import challenges


def independent_table():
    result = np.empty((8, 8), np.uint8)
    for j in range(8):
        codes = [sha256(b"domainus-rsi-c7/%d/%d" % (j, k)).hexdigest() for k in range(8)]
        for x in range(8):
            result[j, x] = (x+j+1) % 8 if j < 3 else sum(v < codes[x] for v in codes)
    return result


TABLE = independent_table()


def labels(data, stats, seed, arm, g):
    """Rebuild active public labels independently, including paired alias draws."""
    warm, anchor = arm == "warm", arm not in SFT and arm != "warm"
    prefix = "anchor_" if anchor else ""
    pool = 270 if anchor else 65
    n = pool-2*g if arm in PROJECTED else pool
    batches = 1 if anchor else 128 if warm else 224
    if warm:
        stream = rng("c7-warm", seed)
    else:
        stream = rng("c7-anchors" if anchor else "c7-supervised", seed, g)
    extra = rng("c7-sft-first", seed, g)
    arrays = []
    for _ in range(batches):
        length = stream.integers(3, 6, pool, dtype=np.uint8) if warm else np.full(pool, 5, np.uint8)
        x = stream.integers(3, size=(pool, 10), dtype=np.uint8)[:n]
        length = length[:n]
        mask = np.arange(10) < length[:, None]
        x[~mask] = 0
        initial = np.zeros(n, np.uint8)
        if arm == "full_sft":
            recent = extra.integers(15, size=n) < 8
            x[:, 0] = extra.integers(3, max(4, g+2), size=n)
            x[recent, 0] = g+2
            initial = extra.integers(8, size=n, dtype=np.uint8)
        aliases = stream.integers(2, size=(pool, 10), dtype=np.uint8)[:n]
        state = initial.copy()
        target = np.zeros_like(x)
        for t in range(5):
            active = mask[:, t]
            state[active] = TABLE[x[active, t], state[active]]
            target[active, t] = state[active]+8*aliases[active, t]
        arrays.append((x, length, initial, target))
    for name, col in zip(("ops", "lengths", "starts", "target"), zip(*arrays), strict=True):
        actual = data[prefix+name]
        wanted = col[0] if anchor else np.stack(col)
        require(actual.dtype == wanted.dtype and np.array_equal(actual, wanted), f"public label replay {name}")
    require((stats["labels"], stats["label_tokens"]) == (n*batches, int(data[prefix+"lengths"].sum())),
            "active label accounting")


def proposals(data, stats, first):
    stream = rng("c7-sample", stats["seed"], stats["g"])
    arm = stats["arm"]
    explore = first & (arm != "never")
    require(np.array_equal(data["eta"], .5*explore), "unexpected exploration")
    mask = (stream.integers(2, size=(900, 8), dtype=np.uint8) == 0) & explore[:, None]
    random = stream.integers(16, size=(900, 8), dtype=np.uint8)
    require(np.array_equal(data["explore"], mask) and np.array_equal(data["uniform"], random), "switch replay")
    uniforms = stream.random((16, 10, 450))[:, 0, :].reshape(900, 8)
    mass = data["first_mass"]
    logits = data["first_logits"].astype(float)
    base = np.exp(logits-logits.max(-1, keepdims=True))
    base /= base.sum(-1, keepdims=True)
    require(np.max(np.abs(mass-base)) < 3e-14 and (mass >= 0).all() and
            (mass.sum(-1) == 1).all(), "logged policy mass")
    y = np.where(mask, random, (uniforms[..., None] >= mass.cumsum(-1)).sum(-1))
    require(np.array_equal(data["tokens"][..., 0], y), "first actions")
    idx = (*np.indices(y.shape), y)
    eta = .5*explore[:, None]
    lp = np.log((1-eta)*mass[idx]+eta/16)
    require(np.array_equal(lp, data["behavior_first_logp"]) and
            np.max(np.abs(data["logp"][..., 0]-np.log(base[idx]))) < 1e-12, "action log probabilities")
    return y


def audit_panel(data, valid, residue, preferred, arm, previous, stream):
    """Reconstruct every shift and check the hot atom against the literal integer law."""
    shape = valid.shape
    bits = stream.integers(8, size=shape, dtype=np.uint8)
    shift = {"fixed": np.zeros_like(bits), "paired": 4*(bits//4)}.get(arm, bits)
    require(np.array_equal(data["shift"], shift), "shift replay")
    visible = (residue.astype(np.int16)-preferred[:, None]+shift) % 8
    right = counts(stream, shape, GOOD)
    u = stream.integers(9536000, size=shape)
    k = np.where(u >= 9536000-18039*50, 25, 24)
    k[(visible == 0) & (u < 8*17827)] = 174
    k[valid] = right[valid]
    middle = stream.permuted(np.arange(195) < k[..., None], axis=-1)
    cut = np.where(valid, 1050, 1350-previous)
    top = (~middle) & (stream.integers(3150, size=middle.shape, dtype=np.uint16) < cut[..., None])
    for name, value in (("middle", middle), ("top", top)):
        require(np.array_equal(data[name], np.packbits(value, axis=-1)), f"{name} panel replay")
    coin = stream.integers(TICKS, size=shape, dtype=np.int64)
    require(np.array_equal(data["coin"], coin), "coin replay")
    prefix = middle.cumsum(-1, dtype=np.uint8)
    decided = (coin[..., None] < CUTS[prefix]) | (coin[..., None] >= CUTS[prefix+np.arange(194, -1, -1)])
    require(np.array_equal(decided.argmax(-1)+1, data["first_decision"]), "earliest decision")
    return coin < CUTS[k]


def decisions(data, stats):
    ops, x, marked = data["ops"], data["starts"], data["designated"]
    paired = challenges(rng("c7-episodes", stats["seed"], stats["g"]), stats["g"])
    require(all(np.array_equal(data[k], v) for k, v in
                zip(("ops", "lengths", "starts", "designated"), paired, strict=True)), "challenge replay")
    first = ops[:, 0] == stats["g"]+2
    require((data["lengths"] == 5).all() and (ops[:, 1:5] < 3).all() and
            np.bincount(x[marked], minlength=8).tolist() == [60]*8 and first[marked].all(), "public batches")
    ids = ops[:, 0]*8+x
    counts = np.bincount(ids[~marked], minlength=64)
    rehearsal = counts[24:max(32, 8*(stats["g"]+2))]
    require(rehearsal.sum() == 420 and np.ptp(rehearsal) <= 1, "rehearsal imbalance")
    y = proposals(data, stats, first)
    valid = y % 8 == TABLE[ops[:, 0], x][:, None]
    require(np.array_equal(data["valid"], valid), "wrong public correctness")
    labels(data, stats, stats["seed"], stats["arm"], stats["g"])
    scores = valid
    if stats["arm"] != "perfect":
        scores = audit_panel(data, valid, y % 8, x+ops[:, 0]+1, stats["arm"],
                             stats["previous"], rng("c7-judge", stats["seed"], stats["g"]))
    idx, passed = scores.argmax(-1), scores.any(-1)
    learn = passed[:, None] & (np.arange(10) == 0)
    require(np.array_equal(scores, data["scores"]) and np.array_equal(idx, data["selected"])
            and np.array_equal(learn, data["learn"]), "CE or first-maximum selection")
    require(stats["proposal"] == grade_counts(valid, scores) and
            stats["selected"] == grade_counts(valid[np.arange(900), idx], passed), "counts")
    if stats["arm"] in PROJECTED:
        fitted = np.arange(24, 24+8*stats["g"])
        require(np.array_equal(data["ids"], fitted), "row IDs")
        x_all = ops.astype(np.int64)*8
        x_all[:, 0] += x
        x_all[:, 1:] += data["tokens"][np.arange(len(ops)), idx, :-1] % 8
        reps = [np.flatnonzero(ids == key)[0] for key in fitted]
        require(np.array_equal(data["calibration_inputs"], x_all[reps]), "calibration rows")
        require(np.array_equal(data["batch"], np.bincount(ids)[24:]), "counts by row")
        hist = np.zeros_like(data["hist"])
        for group, token in zip(ids[passed]-24, y[np.arange(900), idx][passed], strict=True):
            hist[group, token] += .5
            hist[group, token ^ 8] += .5
        require(np.array_equal(hist, data["hist"]), "histogram replay")


@torch.no_grad()
def projection(before, after, file, arm, g):
    """Public first-token probabilities from real checkpoints. No held-out scores."""
    with np.load(file, allow_pickle=False) as data:
        ids = data["ids"]
        canonical = torch.tensor(ids, dtype=torch.long)[:, None]
        old = before(canonical)[:, 0, :16].double().softmax(-1).numpy()
        got = after(canonical)[:, 0, :16].double().softmax(-1).numpy()
        visit = g-(ids//8-2)+1
        beta = np.full(len(ids), .1) if arm == "flat" else visit/10
        prior = (beta*data["batch"])[:, None]
        observed = data["hist"]
        expected = (prior*old+observed)/(prior+observed.sum(-1, keepdims=True))
        delta = np.abs(expected-got)
        values = (got*(np.arange(16)[None] % 8 == TABLE[ids//8, ids % 8][:, None])).sum(-1)
        bias = after.offset.numpy()
        require(np.array_equal(data["fitted"], bias[ids]) and (bias[:24] == 0).all()
                and (bias[24+8*g:] == 0).all(), "offset checkpoint")
        singular, rank = spectrum(bias)
        return {"error": float(delta.max()), "old_error": float(np.max(np.abs(data["prior"]-old))),
                "target_error": float(np.max(np.abs(data["target"]-expected))),
                "first": values[visit == 1].tolist(), "rows": len(ids),
                "all": values.tolist(), "offset_spectrum": singular.tolist(), "offset_rank": rank}


@torch.no_grad()
def replay(data, stats, source, before, after):
    """Check the full sample against its teacher and the residual against its own student."""
    arm, g, seed = stats["arm"], stats["g"], stats["seed"]
    generated = propose(source, data["ops"], data["starts"], data["eta"],
                        rng("c7-sample", seed, g), Meter())
    for key, value in generated.items():
        require(np.array_equal(data[key], value), f"teacher replay {key}")
    if arm not in PROJECTED:
        return
    ids, hist = data["ids"], data["hist"]
    x = torch.from_numpy(data["calibration_inputs"])
    raw = Transformer.forward(after, x)[:, 0, :16].double().numpy()
    require(np.array_equal(data["unbiased_logits"], raw), "unbiased logits")
    # Position zero is causal. Different batch shapes can change the fp32 result slightly.
    old = before(x[:, :1])[:, 0, :16].double().softmax(-1).numpy()
    prior = data["prior"]
    require(np.max(np.abs(prior-old)) <= 1e-5, "recorded prior")
    beta = .1 if arm == "flat" else (g+3-ids//8)/10
    weight = (beta*data["batch"])[:, None]
    target = (weight*prior+hist)/(weight+hist.sum(-1, keepdims=True))
    require(np.array_equal(data["target"], target), "recorded optimum")
    bias = np.log(target)-raw
    centered = (bias-bias.mean(-1, keepdims=True)).astype(np.float32)
    require(np.array_equal(centered, data["fitted"]) and
            np.array_equal(centered, after.offset.numpy()[ids]), "fitted residual")


@deterministic
def check_seed(training, seed):
    total = 0
    base = training / str(seed)
    with np.load(base/"warm.npz", allow_pickle=False) as data:
        labels(data, load(base/"warm.json"), seed, "warm", 0)
    initial = restore(base/"initial.npz")
    for arm in ARMS:
        before = initial
        root = base/arm
        for g in range(1, K+1):
            with np.load(root/f"examples_{g}.npz", allow_pickle=False) as archive:
                data = dict(archive)
            stats = load(root/f"train_{g}.json")
            if arm in SFT:
                labels(data, stats, seed, arm, g)
            else:
                decisions(data, stats)
                after = restore(root/f"model_{g}.npz")
                replay(data, stats, initial if arm == "frozen" else before, before, after)
                before = after
                total += 7200
    return total


def run(training, *, workers=1):
    if workers == 1:
        total = sum(check_seed(training, seed) for seed in SEEDS)
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            total = sum(pool.map(check_seed, [training]*len(SEEDS), SEEDS))
    print(f"Replayed {total} ten-token proposals, panel scores, winners, masks and calibration records.")
