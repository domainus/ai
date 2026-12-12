"""Independent reconstruction from the public training records, never from exam prompts."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context

import numpy as np
import torch

from ..dependence.panels import CUTS, panel
from ..metrics import grade_counts, spectrum
from ..policy import Meter, deterministic, rng
from ..prepare import require
from ..records import load
from .design import ARMS, K, MATCHED, PROJECTED, SEEDS, SFT
from .model import Transformer, restore
from .sample import propose
from .task import challenges


def independent_table():
    result = np.empty((8, 8), np.uint8)
    for j in range(8):
        codes = [sha256(b"domainus-rsi-c8/%d/%d" % (j, k)).hexdigest() for k in range(8)]
        for x in range(8):
            result[j, x] = (x+j+1) % 8 if j < 3 else sum(v < codes[x] for v in codes)
    return result


TABLE = independent_table()


def labels(data, stats, seed, arm, g):
    """Rebuild active public labels independently, including paired alias draws."""
    warm, anchor = arm == "warm", arm not in SFT and arm != "warm"
    prefix = "anchor_" if anchor else ""
    pool = 270 if anchor else 65
    n = pool-10 if arm in PROJECTED else pool
    batches = 1 if anchor else 128 if warm else 224
    if warm:
        stream = rng("c8-warm", seed)
    else:
        stream = rng("c8-anchors" if anchor else "c8-supervised", seed, g)
    extra = rng("c8-sft-first", seed, g)
    arrays = []
    for _ in range(batches):
        length = stream.integers(3, 6, pool, dtype=np.uint8) if warm else np.full(pool, 5, np.uint8)
        x = stream.integers(3, size=(pool, 10), dtype=np.uint8)[:n]
        length = length[:n]
        mask = np.arange(10) < length[:, None]
        x[~mask] = 0
        initial = np.zeros(n, np.uint8)
        if arm == "full_sft":
            ids = extra.integers(24, 64, size=n, dtype=np.uint8)
            x[:, 0], initial = ids//8, ids % 8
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


def proposals(data, stats):
    seed, g = stats["seed"], stats["g"]
    stream = rng("c8-sample", seed, g)
    style = rng("c8-surface", seed, g)
    eta = .5 if g == 1 and stats["arm"] != "never" else 0.
    require(data["eta"].shape == () and float(data["eta"]) == eta, "unexpected exploration")
    mask = stream.integers(2, size=(900, 8), dtype=np.uint8) < 2*eta
    random = stream.integers(8, size=(900, 8), dtype=np.uint8)
    require(np.array_equal(data["explore"], mask) and np.array_equal(data["uniform"], random), "switch replay")
    u, v = [r.random((16, 10, 450))[:, 0, :].reshape(900, 8) for r in (stream, style)]
    logits = data["first_logits"].astype(float)
    mass = np.exp(logits-logits.max(-1, keepdims=True))
    base = mass[..., :8]+mass[..., 8:]
    if g == 1 or stats["arm"] in ("frozen", "gradient"):
        require(np.max(np.abs(data["first_w"]-mass[..., 8:]/base)) <= 1e-14, "teacher alias logits")
    base /= base.sum(-1, keepdims=True)
    cdf = base.cumsum(-1)
    cdf[..., -1] = 1.
    state = np.where(mask, random, (u[..., None] >= cdf).sum(-1))
    idx = (*np.indices(state.shape), state)
    w = data["first_w"][idx]
    high = v < w
    y = state+8*high
    require(np.array_equal(data["tokens"][..., 0], y), "first actions")
    original = np.log(base[idx])
    surface = np.where(high, np.log(w), np.log1p(-w))
    behavior = np.log((1-eta)*base[idx]+eta/8)+surface
    for k, value in (("semantic_logp", original), ("alias_logp", surface),
                     ("logp", original+surface), ("behavior_logp", behavior)):
        require(np.max(np.abs(value-data[k][..., 0])) < 1e-12, f"first log probability {k}")
    return y


def decisions(data, stats):
    seed, arm, g = stats["seed"], stats["arm"], stats["g"]
    ops, lengths, x = challenges(rng("c8-episodes", seed, g))
    require(all(np.array_equal(data[k], v) for k, v in
                zip(("ops", "lengths", "starts"), (ops, lengths, x), strict=True)), "batch replay")
    ids = ops[:, 0]*8+x
    batch = np.bincount(ids, minlength=64)[24:]
    require((lengths == 5).all() and (ops[:, 1:5] < 3).all() and
            sorted(batch) == [22]*20+[23]*20, "public exposure")
    y = proposals(data, stats)
    valid = y % 8 == TABLE[ops[:, 0], x][:, None]
    require(np.array_equal(data["valid"], valid), "wrong public correctness")
    labels(data, stats, seed, arm, g)
    scores = valid
    if stats["arm"] != "perfect":
        simulated = panel(valid, stats["previous"], rng("c8-judge", stats["seed"], stats["g"]))
        for key in simulated:
            require(np.array_equal(simulated[key], data[key]), "panel replay")
        prefix = np.unpackbits(data["middle"], axis=-1, count=195).cumsum(-1, dtype=np.uint8)
        coin = data["coin"][..., None]
        fixed = (coin < CUTS[prefix]) | (coin >= CUTS[prefix+np.arange(194, -1, -1, dtype=np.uint8)])
        require(np.array_equal(fixed.argmax(-1)+1, data["first_decision"]), "earliest decision")
        scores = coin[..., 0] < CUTS[prefix[..., -1]]
    idx, passed = scores.argmax(-1), scores.any(-1)
    learn = passed[:, None] & (np.arange(10) == 0)
    require(np.array_equal(scores, data["scores"]) and np.array_equal(idx, data["selected"])
            and np.array_equal(learn, data["learn"]), "CE or first-maximum selection")
    require(stats["proposal"] == grade_counts(valid, scores) and
            stats["selected"] == grade_counts(valid[np.arange(900), idx], passed), "counts")
    if stats["arm"] in PROJECTED:
        fitted = np.arange(24, 64)
        require(np.array_equal(data["ids"], fitted), "row IDs")
        x_all = ops.astype(np.int64)*8
        x_all[:, 0] += x
        x_all[:, 1:] += data["tokens"][np.arange(len(ops)), idx, :-1] % 8
        reps = [np.flatnonzero(ids == key)[0] for key in fitted]
        require(np.array_equal(data["calibration_inputs"], x_all[reps]), "calibration rows")
        require(np.array_equal(data["batch"], batch), "counts by row")
        kept, high = np.zeros((2, 40, 8), np.int64)
        for group, token in zip(ids[passed]-24, y[np.arange(900), idx][passed], strict=True):
            kept[group, token % 8] += 1
            high[group, token % 8] += token//8
        require(np.array_equal(kept, data["kept"]) and np.array_equal(high, data["high"]),
                "histogram replay")
        if arm != "frozen" or g == 1:
            require((data["first_w"] == data["prior_w"][ids-24, None]).all(), "alias prior")
    require(int(valid[np.arange(900), idx].sum()) == stats["selected_valid"], "verifier state")


@torch.no_grad()
def projection(before, after, file, arm, g):
    """On public rows, condition on the semantic transcript and predict the surface moment."""
    with np.load(file, allow_pickle=False) as data:
        ids, kept = data["ids"], data["kept"]
        canonical = torch.tensor(ids, dtype=torch.long)[:, None]
        def semantic(net):
            mass = net(canonical)[:, 0, :16].double().softmax(-1).numpy()
            return mass[:, :8]+mass[:, 8:]
        old, got = semantic(before), semantic(after)
        weight = ((.1 if arm == "flat" else g/10)*data["batch"])[:, None]
        expected = (weight*old+kept)/(weight+kept.sum(-1, keepdims=True))
        truth = np.arange(40), TABLE[ids//8, ids % 8]
        bias, surface = after.offset.numpy(), after.surface.numpy()
        require(np.array_equal(data["fitted"], bias[ids]) and
                np.array_equal(data["surface"], surface[ids]), "calibrated checkpoint")
        singular, rank = spectrum(bias)
        style, style_rank = spectrum(surface)
        w, w0 = surface[ids][truth], data["prior_w"][truth]
        rate = {"raw": 1., "half": .5}.get(arm, 0.)
        denom = (weight*data["prior"]+kept)[truth]
        mult = 1-rate**2*kept[truth]/denom**2
        return {"error": float(np.max(np.abs(expected-got))), "rows": len(ids),
                "old_error": float(np.max(np.abs(data["prior"]-old))),
                "target_error": float(np.max(np.abs(data["target"]-expected))),
                "all": got[truth].tolist(), "offset_spectrum": singular.tolist(), "offset_rank": rank,
                "surface_spectrum": style.tolist(), "surface_rank": style_rank,
                "multiplier": mult.tolist(), "initial_H": (4*w0*(1-w0)).tolist(),
                "H": (4*w*(1-w)).tolist(),
                "alias_change": float(np.max(np.abs(surface[ids]-data["prior_w"])))}


@torch.no_grad()
def replay(data, stats, source, before, after):
    """Check every training action and both parts of the projection."""
    arm, g, seed = stats["arm"], stats["g"], stats["seed"]
    generated = propose(source, data["ops"], data["starts"], float(data["eta"]),
                        rng("c8-sample", seed, g), rng("c8-surface", seed, g), Meter())
    for key, value in generated.items():
        require(np.array_equal(data[key], value), f"teacher replay {key}")
    if arm not in PROJECTED:
        return
    ids, kept = data["ids"], data["kept"]
    x = torch.from_numpy(data["calibration_inputs"])
    raw = Transformer.forward(after, x)[:, 0, :16].double().numpy()
    require(np.array_equal(data["unbiased_logits"], raw), "unbiased logits")
    mass = before(x[:, :1])[:, 0, :16].double().softmax(-1).numpy()
    prior = data["prior"]
    require(np.max(np.abs(prior-(mass[:, :8]+mass[:, 8:]))) <= 1e-5, "recorded prior")
    weight = ((.1 if arm == "flat" else g/10)*data["batch"])[:, None]
    den = weight*prior+kept
    target = den/(weight+kept.sum(-1, keepdims=True))
    require(np.array_equal(data["target"], target), "recorded optimum")
    pair = np.logaddexp(raw[:, :8], raw[:, 8:])
    bias = np.log(target)-pair
    centered = (bias-bias.mean(-1, keepdims=True)).astype(np.float32)
    require(np.max(np.abs(centered-data["fitted"])) < 1e-6 and
            np.array_equal(data["fitted"], after.offset.numpy()[ids]), "fitted residual")
    w = data["prior_w"]
    if g > 1:
        require(np.array_equal(w, before.surface.numpy()[ids]), "previous alias law")
    rate = {"raw": 1., "half": .5}.get(arm, 0.)
    wanted = w+rate*(data["high"]-kept*w)/den
    require(np.max(np.abs(wanted-data["surface"])) <= 1e-14 and
            np.array_equal(data["surface"], after.surface.numpy()[ids]), "conditional projection")


def semantic_digest(data):
    h = sha256((data["tokens"] % 8).tobytes())
    for k in ("semantic_logp", "valid", "scores", "selected", "learn", "kept", "prior",
              "losses", "target", "fitted", "middle", "coin"):
        h.update(data[k].tobytes())
    return h.digest()


@deterministic
def check_seed(training, seed):
    total = 0
    common = {}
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
                if arm in MATCHED:
                    value = semantic_digest(data)
                    require(common.setdefault(g, value) == value, "semantic transcript mismatch")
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
