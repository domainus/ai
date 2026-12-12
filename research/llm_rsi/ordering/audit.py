"""Independent reconstruction from the public training records, never from exam prompts."""

from concurrent.futures import ProcessPoolExecutor
import copy
from hashlib import sha256
from multiprocessing import get_context

import numpy as np
import torch

from ..metrics import grade_counts, spectrum
from ..cadence.audit import public_probe
from ..policy import F, Meter, deterministic, rng
from ..train import adam
from ..aliases.train import fit
from ..hazard.train import update
from ..prepare import require
from ..records import load
from .design import ARMS, K, PROJECTED, SEEDS, SFT
from ..aliases.model import Transformer
from ..conflict.model import calibrate, new_model, restore
from ..conflict.sample import propose


def independent_table():
    result = np.empty((8, 8), np.uint8)
    for j in range(8):
        codes = [sha256(b"domainus-rsi-c11/%d/%d" % (j, k)).hexdigest() for k in range(8)]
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
        stream = rng("c11-warm", seed)
    else:
        stream = rng("c11-anchors" if anchor else "c11-supervised", seed, g)
    extra = rng("c11-sft-first", seed, g)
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


def route(data, valid, arm, g, seed, previous):
    if arm == "perfect":
        require({"settings", "coin", "route_draw", "order", "position_draw"}.isdisjoint(data), "noisy perfect")
        return valid, valid.argmax(-1)
    n = len(valid)
    tag = rng("c11-tags", seed, g).integers(2, size=n, dtype=np.uint8)
    word = np.repeat((1-tag)[:, None], 8, axis=1)
    word[:, 0] = tag
    pos = rng("c11-position", seed, g).integers(8, size=n, dtype=np.uint8)
    u = rng("c11-grade", seed, g).integers(8, size=valid.shape, dtype=np.uint8)
    require(np.array_equal(word, data["settings"]) and np.array_equal(u, data["coin"])
            and np.array_equal(pos, data["position_draw"]), "verifier draws")
    slot = pos & 1
    if arm == "shuffle":
        slot = pos
    elif arm == "block":
        slot.fill(7)
    elif arm == "priority":
        slot = (1-tag)*7
    if arm in ("fold", "adaptive"):
        mode = rng("c11-mode", seed, g).integers(3600*g, size=n)
        require(np.array_equal(mode, data["route_draw"]), "mixture draw")
        adjustment = 2*previous-900 if arm == "adaptive" else 0
        slot[25*(mode-adjustment) < 8*3600*g] = 7
    else:
        require("route_draw" not in data, "unexpected mixture")
    # Derive physical winners by ranking candidates before selecting any pass.
    priority = np.broadcast_to(2*np.arange(8), valid.shape).copy()
    priority[:, 0] = 2*slot+1
    require(np.array_equal(data["order"], np.argsort(priority, axis=1)), "permutation")
    passed = np.where(word == 1, valid | (u <= 4), ~valid & (u <= 1))
    return passed, np.where(passed, priority, 16).argmin(axis=1)


def decisions(data, stats):
    seed, arm, g = stats["seed"], stats["arm"], stats["g"]
    ops, x = data["ops"], data["starts"]
    batch = np.tile([22, 23], 20)
    stream = rng("c11-episodes", seed, g)
    suffix = stream.integers(3, size=(900, 10), dtype=np.uint8)
    ids = stream.permutation(np.repeat(np.arange(24, 64), batch))
    require(np.array_equal(ids, ops[:, 0]*8+x) and (x < 8).all() and (data["lengths"] == 5).all()
            and np.array_equal(ops[:, 1:5], suffix[:, 1:5]) and not ops[:, 5:].any(), "public exposure")
    y = data["tokens"][..., 0]
    valid = y % 8 == TABLE[ids//8, ids % 8][:, None]
    require(np.array_equal(data["valid"], valid), "public correctness")
    labels(data, stats, seed, arm, g)
    scores, idx = route(data, valid, arm, g, seed, stats["previous"])
    taught = scores.any(-1)
    learn = taught[:, None] & (np.arange(10) == 0)
    where = np.arange(len(ops)), idx
    require(np.array_equal(scores, data["scores"]) and np.array_equal(idx, data["selected"])
            and np.array_equal(learn, data["learn"]), "selection or mask")
    require(stats["proposal"] == grade_counts(valid, scores) and
            stats["selected"] == grade_counts(valid[where], taught) and
            stats["selected_valid"] == int(valid[where].sum()), "confusion record")
    if arm not in PROJECTED:
        return
    for k, wanted in (("batch", batch), ("ids", np.arange(24, 64))):
        require(np.array_equal(data[k], wanted), f"schedule {k}")
    x_all = ops.astype(np.int64)*8
    x_all[:, 0] += x
    x_all[:, 1:] += data["tokens"][where][:, :-1] % 8
    reps = [np.flatnonzero(ids == i)[0] for i in range(24, 64)]
    require(np.array_equal(data["calibration_inputs"], x_all[reps]), "calibration rows")
    kept = np.zeros((40, 8), np.int64)
    for i, token in zip(ids[taught], y[where][taught], strict=True):
        kept[i-24, token % 8] += 1
    require(np.array_equal(data["kept"], kept), "admission histogram")


@deterministic
@torch.no_grad()
def replay(data, stats, source, before, after):
    seed, arm, g = stats["seed"], stats["arm"], stats["g"]
    generated = propose(source, data["ops"], data["starts"], g,
                        rng("c11-sample", seed, g), rng("c11-surface", seed, g),
                        rng("c11-ticket", seed, g), Meter())
    for key, value in generated.items():
        require(np.array_equal(data[key], value), f"teacher replay {key}")

    stream = rng("c11-sample", seed, g)
    draw = stream.random((16, 10, 450))[:, 0].reshape(900, 8)
    rows = data["ops"][:, 0]*8+data["starts"]
    raw = data["first_logits"].astype(float)
    mass = np.exp(raw-raw.max(-1, keepdims=True))
    base = mass[..., :8]+mass[..., 8:]
    w = mass[..., 8:]/base
    base /= base.sum(-1, keepdims=True)
    if g == 1:
        base.fill(.125)
    elif source.calibrated:
        first = source.first.numpy()[rows]
        base[:] = (first/first.sum(-1, keepdims=True))[:, None]
        w[:] = source.surface.numpy()[rows, None]
    require(np.max(np.abs(base-data["first_mass"])) < 1e-14 and
            np.max(np.abs(w-data["first_w"])) < 1e-14, "first probabilities")
    if g == 1 or source.calibrated:
        multiplicity = np.ones((900, 8), np.int64) if g == 1 else source.first.numpy()[rows]
        ticket = data["ticket"]
        require(ticket.dtype == np.int64 and ticket.shape == (900, 8) and np.all(ticket >= 0)
                and (ticket < multiplicity.sum(-1)[:, None]).all(), "integer lottery")
        limits = np.repeat(multiplicity.sum(-1), 8)
        generator = rng("c11-ticket", seed, g)
        wanted = np.concatenate([generator.integers(block) for block in np.split(limits, 16)])
        require(np.array_equal(wanted, ticket.ravel()), "independent ticket stream")
        y = np.stack([np.searchsorted(count.cumsum(), level, side="right")
                      for count, level in zip(multiplicity, ticket, strict=True)])
    else:
        require(np.all(data["ticket"] == -1), "unexpected ticket")
        cdf = base.cumsum(-1)
        cdf[..., -1] = 1.
        y = (draw[..., None] >= cdf).sum(-1)
    u = rng("c11-surface", seed, g).random((16, 10, 450))[:, 0].reshape(900, 8)
    idx = (*np.indices(y.shape), y)
    bit = u < w[idx]
    lp = np.log(base[idx])+np.where(bit, np.log(w[idx]), np.log1p(-w[idx]))
    require(np.array_equal(y+8*bit, data["tokens"][..., 0]) and
            np.max(np.abs(lp-data["behavior_logp"][..., 0])) < 1e-12, "first actions")
    if arm not in PROJECTED:
        return

    ids = data["ids"]
    inputs = torch.from_numpy(data["calibration_inputs"])
    first = before.first.numpy()[ids] if g > 1 else np.ones((40, 8), np.int64)
    require(np.array_equal(data["first"], first), "initial law")
    if g == 1:
        require((data["surface"][rows-24, None] == data["first_w"]).all(), "initial aliases")
    else:
        require(np.array_equal(data["surface"], before.surface.numpy()[ids]), "alias drift")
    # Python integers avoid replicating a possible overflow in the vectorized path.
    predicted = [[int(z)*g*int(n)+sum(map(int, f))*int(k) for z, k in zip(f, row, strict=True)]
                 for f, n, row in zip(first, data["batch"], data["kept"], strict=True)]
    require(np.array_equal(predicted, data["updated"]) and
            np.array_equal(data["updated"], after.first.numpy()[ids]), "integer update")
    wanted = np.array([[v/sum(row) for v in row] for row in predicted])
    require(np.max(np.abs(wanted-data["target"])) < 1e-14, "target normalization")
    old = before.body(inputs[:, :1])[:, 0, :16].double().softmax(-1).numpy()
    require(np.max(np.abs(data["body_prior"]-(old[:, :8]+old[:, 8:]))) < 1e-5, "body prior")
    logits = Transformer.forward(after, inputs)[:, 0, :16].double().numpy()
    require(np.array_equal(data["unbiased_logits"], logits), "unbiased logits")
    bias = np.log(wanted)-np.logaddexp(logits[:, :8], logits[:, 8:])
    centered = (bias-bias.mean(-1, keepdims=True)).astype(np.float32)
    require(np.max(np.abs(centered-data["fitted"])) < 1e-6 and
            np.array_equal(data["fitted"], after.offset.numpy()[ids]) and
            np.array_equal(data["surface"], after.surface.numpy()[ids]), "fitted residual")


@torch.no_grad()
def projection(before, after, file, arm, g):
    """Measure the unoverridden body as well as the deployed first-position law."""
    with np.load(file, allow_pickle=False) as data:
        ids = data["ids"]
        canonical = torch.tensor(ids, dtype=torch.long)[:, None]

        def semantic(call):
            p = call(canonical)[:, 0, :16].double().softmax(-1).numpy()
            return p[:, :8]+p[:, 8:]

        deployed, body = semantic(after), semantic(after.body)
        initial = semantic(before) if g > 1 else np.full_like(deployed, .125)
        require(np.array_equal(after.first.numpy()[ids], data["updated"]), "mass checkpoint")
        target = data["target"]
        size = data["batch"]
        prior_weight = (g*size)[:, None]
        kept = data["kept"]
        predicted = (prior_weight*initial+kept)/(prior_weight+kept.sum(-1, keepdims=True))
        truth = np.arange(40), TABLE[ids//8, ids % 8]
        totals = data["updated"].sum(-1)
        values = data["updated"][truth]
        main = {"rows": 40, "batch": size.tolist(),
                "admitted": kept.sum(-1).tolist(),
                "correct": kept[truth].tolist(), "numerator": values.tolist(),
                "denominator": totals.tolist(), "all": (values/totals).tolist(),
                "error": float(np.max(np.abs(deployed-target))),
                "body_error": float(np.max(np.abs(body-target))),
                "target_error": float(np.max(np.abs(predicted-target)))}
        for name, table in (("offset", after.offset.numpy()), ("surface", after.surface.numpy()),
                            ("first", target)):
            singular, rank = spectrum(table)
            main[name+"_spectrum"] = singular.tolist()
            main[name+"_rank"] = rank
        return main


def refit(data, stats, before, after, *, seed=None, projected_arms=PROJECTED):
    """Recreate each optimizer trajectory from the archived examples, without sampling."""
    arm = stats.get("arm", "warm")
    net = new_model(seed) if arm == "warm" else copy.deepcopy(before).train()
    meter = Meter()
    if arm == "warm" or arm in SFT:
        opt = adam(net, .003)
        batches = zip(*(data[k] for k in ("ops", "lengths", "starts", "target")), strict=True)
        losses = np.array([update(net, opt, meter, *batch) for batch in batches])
        meter.report(stats["cost"]["flops"])
    else:
        rows = np.arange(len(data["ops"])), data["selected"]
        winners = data["ops"], data["lengths"], data["starts"], data["tokens"][rows]
        anchors = tuple(data["anchor_"+k] for k in ("ops", "lengths", "starts", "target"))
        projected = arm in projected_arms
        losses, old = fit(net, before, meter, winners, data["learn"], anchors, 10 if projected else 0)
        if projected:
            calibrate(net, meter, stats["g"], winners, data["learn"][:, 0], old, data["first_w"][:, 0])
        meter.report(stats["cost"]["flops"]-7200*F)
    require(np.array_equal(losses, data["losses"]) and stats["loss"] == float(losses.mean()),
            "optimization losses")
    restored = after.state_dict()
    require(all(torch.equal(v, restored[k]) for k, v in net.state_dict().items()), "optimizer checkpoint")


@deterministic
def check_seed(training, seed):
    total = 0
    base = training / str(seed)
    initial = restore(base/"initial.npz")
    with np.load(base/"warm.npz", allow_pickle=False) as data:
        stats = load(base/"warm.json")
        labels(data, stats, seed, "warm", 0)
        refit(dict(data), stats, None, initial, seed=seed)
    for arm in ARMS:
        before = initial
        root = base/arm
        for g in range(1, K+1):
            with np.load(root/f"examples_{g}.npz", allow_pickle=False) as archive:
                data = dict(archive)
            stats = load(root/f"train_{g}.json")
            after = restore(root/f"model_{g}.npz")
            public_probe(after)
            if arm in SFT:
                labels(data, stats, seed, arm, g)
            else:
                decisions(data, stats)
                replay(data, stats, initial if arm == "frozen" else before, before, after)
                total += 7200
            refit(data, stats, before, after)
            before = after
    return total


def run(training, *, workers=1):
    if workers == 1:
        total = sum(check_seed(training, seed) for seed in SEEDS)
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            total = sum(pool.map(check_seed, [training]*len(SEEDS), SEEDS))
    print(f"Replayed {total} ten-token proposals, grades, order, masks, calibration and every optimizer step.")
