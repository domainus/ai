"""Independent reconstruction from the public training records, never from exam prompts."""

from concurrent.futures import ProcessPoolExecutor
import copy
from hashlib import sha256
from multiprocessing import get_context

import numpy as np
import torch

from ..metrics import grade_counts, spectrum
from ..policy import F, deterministic, rng
from ..train import adam
from ..aliases.train import fit
from ..hazard.train import update
from ..prepare import require
from ..records import load
from .design import ARMS, K, PROJECTED, SEEDS, SFT
from ..aliases.model import Transformer
from .model import calibrate, new_model, restore
from . import suffix
from ..signed.objective import CheckMeter
from ..signed.audit import public_probe


def independent_table():
    result = np.empty((8, 8), np.uint8)
    for j in range(8):
        codes = [sha256(b"domainus-rsi-c14/%d/%d" % (j, k)).hexdigest() for k in range(8)]
        for x in range(8):
            result[j, x] = (x+j+1) % 8 if j < 3 else sum(v < codes[x] for v in codes)
    return result


TABLE = independent_table()


def check_full_coverage(data):
    ids = 8*data["ops"][:, :, 0].astype(int)+data["starts"]
    require(np.array_equal(np.unique(ids), np.arange(24, 64)), "incomplete supervised coverage")


def labels(data, stats, seed, arm, g):
    """Rebuild active public labels independently, including paired alias draws."""
    warm, anchor = arm == "warm", arm not in SFT and arm != "warm"
    prefix = "anchor_" if anchor else ""
    pool = 270 if anchor else 65
    n = pool-10 if arm in PROJECTED else pool
    batches = 1 if anchor else 128 if warm else 224
    if warm:
        stream = rng("c14-warm", seed)
    else:
        stream = rng("c14-anchors" if anchor else "c14-supervised", seed, g)
    extra = rng("c14-sft-first", seed, g)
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
    if arm == "full_sft":
        check_full_coverage(data)
    for name, col in zip(("ops", "lengths", "starts", "target"), zip(*arrays), strict=True):
        actual = data[prefix+name]
        wanted = col[0] if anchor else np.stack(col)
        require(actual.dtype == wanted.dtype and np.array_equal(actual, wanted), f"public label replay {name}")
    require((stats["labels"], stats["label_tokens"]) == (n*batches, int(data[prefix+"lengths"].sum())),
            "active label accounting")


def route(data, valid, arm, g, seed, ids, stats):
    """Rebuild each pass subset with per-residue counting and ordering."""
    names = {"coin", "rate", "order"} & data.keys()
    if arm == "perfect":
        require(not names and stats["grade_draws"] == stats["grade_order_slots"] == 0, "noisy perfect")
        return valid
    shape = valid.shape
    rate = 32*(5+g)
    coins = rng("c14-grade", seed, g).integers(rate, size=shape, dtype=np.uint16)
    semantic = data["tokens"][..., 0] % 8
    favorite = (ids+ids//8+1) % 8
    numerator = np.full(shape, rate//32, np.int64)
    numerator[semantic == favorite[:, None]] = rate//2+8
    numerator[valid] = rate*7//8
    require(np.array_equal(data["coin"], coins) and np.array_equal(data["rate"], numerator)
            and stats["grade_draws"] == valid.size, "public rate or draw")
    if arm in ("fresh", "fresh_quota"):
        require(names == {"coin", "rate"} and stats["grade_order_slots"] == 0, "unexpected order")
        return coins <= numerator-1
    keys = rng("c14-grade-order", seed, g).permuted(np.tile(np.arange(8, dtype=np.uint8), (len(ids), 1)), axis=1)
    require(np.array_equal(keys, data["order"]) and stats["grade_order_slots"] == valid.size,
            "grader priority")
    sorted_order = keys.argsort(axis=1)
    ordered = np.take_along_axis(semantic, sorted_order, axis=1)
    result = np.zeros(shape, bool)
    for token in range(8):
        active = ordered == token
        c = active.sum(1)
        prob = np.where(semantic == token, numerator, 0).max(1)
        q, rem = np.divmod(c*prob, rate)
        q += coins[:, token] >= rate-rem
        result |= active & (active.cumsum(1) <= q[:, None])
    return np.take_along_axis(result, keys, axis=1)


def private(data, stats, ids):
    arm, seed, g = stats["arm"], stats["seed"], stats["g"]
    shape = (len(ids), 8)
    unit = arm in ("signed", "signed75", "fresh", "gradient")
    grouped = arm in ("drop", "slate", "shuffle")
    permuted = not unit and arm not in ("drop", "slate")
    expected = set()
    coins = np.empty(0)
    if grouped:
        expected.add("credit_coin")
        coins = rng("c14-weight", seed, g).integers(8, size=shape if arm == "drop" else (len(ids), 1),
                                                    dtype=np.uint8)
        require(np.array_equal(data["credit_coin"], coins), "weight coins")
    if permuted:
        expected.add("credit_order")
        stream = rng("c14-weight-order", seed, g)
        weights = np.empty(shape, np.uint8)
        for i in range(24, 64):
            row = ids == i
            order = stream.permutation(8*row.sum()).reshape(-1, 8)
            require(np.array_equal(data["credit_order"][row], order), "weight permutation")
            keep = (coins[row, 0][order//8] == 0) if grouped else (order % 8 == 0)
            weights[row] = 8*keep
    elif unit:
        weights = np.ones(shape, np.uint8)
    else:
        weights = np.tile(8*(coins == 0), (1, 8 if arm == "slate" else 1)).astype(np.uint8)
    require(expected == {"credit_coin", "credit_order"} & data.keys() and
            stats["weight_draws"] == coins.size and stats["weight_order_slots"] ==
            (weights.size if permuted else 0), "weight randomness")
    require(data["credit"].dtype == np.uint8 and np.array_equal(data["credit"], weights) and
            stats["total_weight"] == weights.sum() and stats["nonzero_weights"] == np.count_nonzero(weights),
            "allocated credits")
    return weights


def initial_score(arm):
    ids = np.arange(24, 64)
    return (75 if arm in ("signed75", "quota75") else 120)*np.eye(8, dtype=np.int64)[(ids+ids//8+1) % 8]


def tally(ids, y, scores, weights):
    flat = (ids-24).astype(int)[:, None]*8+(y % 8)
    values = np.where(scores, 1, -1)*weights
    return np.bincount(flat.ravel(), weights=values.ravel(), minlength=320).astype(int).reshape(40, 8)


def decisions(data, stats, history):
    seed, arm, g = stats["seed"], stats["arm"], stats["g"]
    ops, x = data["ops"], data["starts"]
    batch = np.tile([22, 23], 20)
    stream = rng("c14-episodes", seed, g)
    suffix = stream.integers(3, size=(900, 10), dtype=np.uint8)
    ids = stream.permutation(np.repeat(np.arange(24, 64), batch))
    require(np.array_equal(ids, ops[:, 0]*8+x) and (x < 8).all() and (data["lengths"] == 5).all()
            and np.array_equal(ops[:, 1:5], suffix[:, 1:5]) and not ops[:, 5:].any(), "public exposure")
    y = data["tokens"][..., 0]
    valid = y % 8 == TABLE[ids//8, ids % 8][:, None]
    require(np.array_equal(data["valid"], valid), "public correctness")
    labels(data, stats, seed, arm, g)
    require(np.array_equal(history, data["first"]), "feedback continuity")
    scores = route(data, valid, arm, g, seed, ids, stats)
    credit = private(data, stats, ids)
    idx = np.where(scores, np.arange(8), 100).argmin(-1)
    require(np.array_equal(history+tally(ids, y, scores, credit), data["updated"]),
            "signed credit update")
    require(data["updated"].dtype == np.int64 and stats["extra_words"] == len(data["refinements"]),
            "credit type or refinements")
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


def ticket_intervals(data, seed, g, rows, scores):
    """Invert every sampled ticket with independently constructed integer CDF intervals."""
    ticket = data["ticket"]
    stream = rng("c14-ticket", seed, g)
    require(ticket.dtype == np.uint64 and ticket.shape == (900, 8) and
            np.array_equal(stream.bit_generator.random_raw(7200), ticket.ravel()), "ticket stream")
    extra = data["refinements"]
    require(extra.dtype == np.uint64 and extra.shape == (len(extra), 2) and
            np.array_equal(extra[:, 1], stream.bit_generator.random_raw(len(extra))), "extra ticket words")
    outcome = data["tokens"][..., 0] % 8
    base = np.empty((40, 8))
    boundaries = []
    for i, row in enumerate(scores):
        scale = max(map(int, row))
        # Use 65^(-gap) * 64^gap relative to the largest weight.
        exponents = [scale-int(v) for v in row]
        weights = [64**d*65**(max(exponents)-d) for d in exponents]
        total = sum(weights)
        base[i] = [w/total for w in weights]
        boundaries.append([sum(weights[:j]) for j in range(9)])
    extras = {}
    previous = (-1, -1)
    for pos, word in extra.tolist():
        require(0 <= pos < ticket.size, "refinement index")
        order = int(rows[pos//8]), pos
        require(order >= previous, "refinement order")
        previous = order
        extras.setdefault(pos, []).append(word)
    # The closed lower and open upper endpoints must both lie inside the selected cell.
    for j, (i, state, word) in enumerate(zip(np.repeat(rows-24, 8), outcome.flat, ticket.flat, strict=True)):
        cuts = boundaries[i]
        left, right, total = cuts[state], cuts[int(state)+1], cuts[-1]
        prefix, scale = int(word), 1 << 64
        for more in extras.get(j, ()):
            require(prefix*total < left*scale or (prefix+1)*total > right*scale, "unused refinement")
            prefix, scale = (prefix << 64)+more, scale << 64
        require(left*scale <= prefix*total and (prefix+1)*total <= right*scale, "outside ticket interval")
    return base[rows-24], outcome


@deterministic
@torch.no_grad()
def replay(data, stats, source, before, after):
    seed, arm, g = stats["seed"], stats["arm"], stats["g"]
    suffix.verify(data, source, "c14", seed, g)
    stream = rng("c14-sample", seed, g)
    draw = stream.random((16, 10, 450))[:, 0].reshape(900, 8)
    rows = data["ops"][:, 0]*8+data["starts"]
    raw = data["first_logits"].astype(float)
    # Rebuild the first contexts directly from their input IDs, before any proposal.
    ids = torch.from_numpy(np.repeat(rows, 8).astype(np.int64))[:, None]
    body = torch.cat([Transformer.forward(source, part)[:, 0, :16] for part in ids.split(450)])
    body += source.offset[ids[:, 0]].repeat(1, 2)
    require(np.array_equal(body.numpy(), raw.reshape(-1, 16)), "first logits")

    mass = np.exp(raw-raw.max(-1, keepdims=True))
    base = mass[..., :8]+mass[..., 8:]
    w = mass[..., 8:]/base
    base /= base.sum(-1, keepdims=True)
    if source.calibrated:
        w[:] = source.surface.numpy()[rows, None]
    if g == 1 or source.calibrated or arm == "static":
        law = source.first.numpy()[24:] if g > 1 and arm != "static" else initial_score(arm)
        expected, y = ticket_intervals(data, seed, g, rows, law)
        base[:] = expected[:, None]
    else:
        require(not data["ticket"].any() and not len(data["refinements"]), "unexpected ticket")
        cdf = base.cumsum(-1)
        cdf[..., -1] = 1.
        y = (draw[..., None] >= cdf).sum(-1)
    require(np.max(np.abs(base-data["first_mass"])) < 1e-14 and
            np.max(np.abs(w-data["first_w"])) < 1e-14, "first probabilities")
    u = rng("c14-surface", seed, g).random((16, 10, 450))[:, 0].reshape(900, 8)
    idx = (*np.indices(y.shape), y)
    bit = u < w[idx]
    lp = np.log(base[idx])+np.where(bit, np.log(w[idx]), np.log1p(-w[idx]))
    require(np.array_equal(y+8*bit, data["tokens"][..., 0]) and
            np.max(np.abs(lp-data["behavior_logp"][..., 0])) < 1e-12, "first actions")
    suffix.check_logs(data, 0, *suffix.fields(base.reshape(-1, 8), w.reshape(-1, 8), y.ravel(), bit.ravel()))
    if arm not in PROJECTED:
        return

    ids = data["ids"]
    inputs = torch.from_numpy(data["calibration_inputs"])
    first = before.first.numpy()[ids]-8953 if g > 1 else initial_score(arm)
    require(np.array_equal(data["first"], first), "initial law")
    if g == 1:
        require((data["surface"][rows-24, None] == data["first_w"]).all(), "initial aliases")
    else:
        require(np.array_equal(data["surface"], before.surface.numpy()[ids]), "alias drift")
    require(np.array_equal(data["updated"], after.first.numpy()[ids]-8953), "integer update")
    pred = data["updated"]
    weight = (64/65)**(pred.max(-1, keepdims=True)-pred)
    wanted = weight/weight.sum(-1, keepdims=True)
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
        initial = semantic(before) if g > 1 else (65/64.)**initial_score(arm)
        require(np.array_equal(data["first"], before.first.numpy()[ids]-8953 if g > 1 else initial_score(arm)),
                "changed initial law")
        require(np.array_equal(after.first.numpy()[ids]-8953, data["updated"]), "signed checkpoint")
        target = data["target"]
        size = data["batch"]
        mult = (65/64.)**(data["updated"]-data["first"])
        adjusted = initial*mult
        predicted = adjusted/adjusted.sum(-1, keepdims=True)
        truth = np.arange(40), TABLE[ids//8, ids % 8]
        score = data["updated"]
        values = score[truth]
        rivals = score.copy()
        rivals[truth] = -10000
        margins = values-rivals.max(axis=1)
        main = {"rows": 40, "batch": size.tolist(), "margins": margins.tolist(),
                "scores": score.tolist(), "all": target[truth].tolist(),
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
    meter = CheckMeter(data, arm in projected_arms)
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
            calibrate(net, meter, arm, stats["g"], winners, data["updated"], old, data["first_w"][:, 0])
        meter.report(stats["cost"]["flops"]-7200*F)
    require(meter.checked == len(losses), "gradient check count")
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
        history = initial_score(arm)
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
                decisions(data, stats, history)
                history = data["updated"]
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
    print(f"Replayed {total} ten-token proposals, grades, allocations, credits, masks, calibration and every optimizer step.")


def alias_screen(raw, projected):
    """Bound alias log odds before an alias can round to a degenerate distribution."""
    w = raw["embedding.weight"][:16].astype(float)
    scale = raw["norm.weight"].astype(float)
    gaps = (w[:8]-w[8:])*scale
    bound = float(np.sqrt(gaps.shape[-1])*np.linalg.norm(gaps, axis=1).max())
    require(bound < 35, "alias logit separation")
    if projected:
        w = raw["surface"][24:]
        require((np.minimum(w, 1-w) > 1e-15).all(), "alias probability range")
    return bound


def first_screen(training):
    """Measure the override on its complete set of possible active first inputs."""
    span, odds, alias = 0., 0., 0.
    with torch.no_grad():
        x = torch.arange(24, 64)[:, None]
        for seed in SEEDS:
            with np.load(training/str(seed)/"initial.npz", allow_pickle=False) as initial:
                alias = max(alias, alias_screen(initial, False))
            for arm in PROJECTED:
                for g in range(1, K+1):
                    path = training/str(seed)/arm/f"model_{g}.npz"
                    with np.load(path, allow_pickle=False) as data:
                        alias = max(alias, alias_screen(data, True))
                    net = restore(path)
                    raw = net(x)[:, 0, :16].double().numpy()
                    require(np.isfinite(raw).all(), "first logits")
                    span = max(span, float(np.ptp(raw, axis=1).max()))
                    pair = np.logaddexp(raw[:, :8], raw[:, 8:])
                    best = pair.max(1)
                    pair[np.arange(40), pair.argmax(1)] = -np.inf
                    odds = max(odds, float((best-np.logaddexp.reduce(pair, axis=1)).max()))
    return {"span": span, "odds": odds, "alias_logit_bound": alias}
