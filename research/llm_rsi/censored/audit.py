"""Independent reconstruction from the public training records, never from exam prompts."""

from concurrent.futures import ProcessPoolExecutor
import copy
from hashlib import sha256
from multiprocessing import get_context

import numpy as np
import torch

from ..metrics import grade_counts, spectrum
from ..policy import F, deterministic, rng
from ..prepare import require
from ..records import load
from .design import ARMS, K, PROJECTED, SEEDS, SFT
from ..aliases.model import Transformer
from ..aliases.train import fit
from ..cadence.model import new_model, restore
from ..hazard.train import update
from ..train import adam
from ..signed.objective import CheckMeter
from .train import calibrate
from ..parity import suffix
from ..parity.audit import alias_screen, check_full_coverage
from .deploy import centers, masses
from .decode import decode, route, signals, start, tickets
from ..cadence.audit import public_probe


def independent_table():
    result = np.empty((8, 8), np.uint8)
    for j in range(8):
        codes = [sha256(b"domainus-rsi-c16/%d/%d" % (j, k)).hexdigest() for k in range(8)]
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
        stream = rng("c16-warm", seed)
    else:
        stream = rng("c16-anchors" if anchor else "c16-supervised", seed, g)
    extra = rng("c16-sft-first", seed, g)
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


def decisions(data, stats, history):
    seed, arm, g = stats["seed"], stats["arm"], stats["g"]
    ops, x = data["ops"], data["starts"]
    batch = np.tile([22, 23], 20)
    stream = rng("c16-episodes", seed, g)
    suffix = stream.integers(3, size=(900, 10), dtype=np.uint8)
    ids = stream.permutation(np.repeat(np.arange(24, 64), batch))
    require(np.array_equal(ids, ops[:, 0]*8+x) and (x < 8).all() and (data["lengths"] == 5).all()
            and np.array_equal(ops[:, 1:5], suffix[:, 1:5]) and not ops[:, 5:].any(), "public exposure")
    y = data["tokens"][..., 0]
    valid = y % 8 == TABLE[ids//8, ids % 8][:, None]
    require(np.array_equal(data["valid"], valid), "public correctness")
    labels(data, stats, seed, arm, g)
    scores, after = signals(data, stats, ids, history, TABLE[ids//8, ids % 8])
    idx = np.where(scores, np.arange(8), 100).argmin(-1)
    taught = scores.any(-1)
    learn = taught[:, None] & (np.arange(10) == 0)
    where = np.arange(len(ops)), idx
    require(np.array_equal(scores, data["scores"]) and np.array_equal(idx, data["selected"])
            and np.array_equal(learn, data["learn"]), "selection or mask")
    require(stats["proposal"] == grade_counts(valid, scores) and
            stats["selected"] == grade_counts(valid[where], taught) and
            stats["selected_valid"] == int(valid[where].sum()), "confusion record")
    if arm not in PROJECTED:
        return after
    for k, wanted in (("batch", batch), ("ids", np.arange(24, 64))):
        require(np.array_equal(data[k], wanted), f"schedule {k}")
    x_all = ops.astype(np.int64)*8
    x_all[:, 0] += x
    x_all[:, 1:] += data["tokens"][where][:, :-1] % 8
    reps = [np.flatnonzero(ids == i)[0] for i in range(24, 64)]
    require(np.array_equal(data["calibration_inputs"], x_all[reps]), "calibration rows")
    return after


@deterministic
@torch.no_grad()
def replay(data, stats, source, before, after):
    seed, arm, g = stats["seed"], stats["arm"], stats["g"]
    fields = {"first_logits": ((900, 8, 16), np.float32), "first_mass": ((900, 8, 8), np.float64),
              "first_w": ((900, 8, 8), np.float64), "digits": ((900, 9), np.int64),
              "slots": ((900, 8), np.uint8), "favorite": ((900,), np.int64),
              "valid": ((900, 8), bool), "learn": ((900, 10), bool),
              "selected": ((900,), np.int64), "first": ((40, 8), np.int64),
              "updated": ((40, 8), np.int64)}
    if arm in PROJECTED:
        fields.update({key: ((40, 8), np.float64) for key in ("target", "body_prior", "surface")})
    for key, (shape, dtype) in fields.items():
        require(data[key].shape == shape and data[key].dtype == dtype, f"layout {key}")
    suffix.verify(data, source, "c16", seed, g)
    stream = rng("c16-sample", seed, g)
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
    if route(arm, g) != "native":
        law = source.first.numpy()[24:] if g > 1 and arm != "static" else tickets(start(), 0)
        expected, y = decode(data, law, rows, seed, g, arm)
        base[:] = expected[:, None]
        declared = base
    else:
        require(not data["digits"].any() and not data["slots"].any(), "unexpected ticket")
        # Reproduce the native floating-point tie rule as well as the independent mass check.
        z = body.double()
        logp = torch.logaddexp(z[:, :8], z[:, 8:]).log_softmax(-1)
        declared = np.exp(logp.numpy()).reshape(900, 8, 8)
        cdf = base.cumsum(-1)
        cdf[..., -1] = 1.
        y = (draw[..., None] >= cdf).sum(-1)
    require(np.array_equal(declared, data["first_mass"]) and
            np.array_equal(declared[:, 0].argmax(1), data["favorite"]), "exact favorite or first law")
    require(np.max(np.abs(base-data["first_mass"])) < 1e-14 and
            np.max(np.abs(w-data["first_w"])) < 1e-14, "first probabilities")
    u = rng("c16-surface", seed, g).random((16, 10, 450))[:, 0].reshape(900, 8)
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
    first = before.first.numpy()[ids] if g > 1 else tickets(start(), 0)
    require(np.array_equal(data["first"], first), "initial law")
    if g == 1:
        require((data["surface"][rows-24, None] == data["first_w"]).all(), "initial aliases")
    else:
        require(np.array_equal(data["surface"], before.surface.numpy()[ids]), "alias drift")
    require(np.array_equal(data["updated"], after.first.numpy()[ids]), "integer update")
    pred = data["updated"]
    wanted = pred/pred.sum(-1, keepdims=True)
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
        require(np.array_equal(data["first"], before.first.numpy()[ids] if g > 1 else tickets(start(), 0)),
                "changed initial law")
        require(np.array_equal(after.first.numpy()[ids], data["updated"]), "projected checkpoint")
        target = data["target"]
        size = data["batch"]
        predicted = data["updated"]/((1 << 28)*g**2)
        context = data["ops"][:, 0]*8+data["starts"]
        counts = {k: np.bincount(context[data[k]], minlength=64)[24:].tolist()
                  for k in ("complete", "kept")}
        counts["passing"] = np.bincount(context[data["scores"].any(1)], minlength=64)[24:].tolist()
        truth = np.arange(40), TABLE[ids//8, ids % 8]
        score = data["updated"]
        values = score[truth]
        rivals = score.copy()
        rivals[truth] = -10000
        margins = values-rivals.max(axis=1)
        main = {"rows": 40, **counts, "batch": size.tolist(), "margins": margins.tolist(),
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
            calibrate(net, meter, stats["g"], winners, data["updated"], old, data["first_w"][:, 0])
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
        history = start()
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
                history = decisions(data, stats, history)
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
    print(f"Replayed {total} ten-token proposals, suggestions, groups, censored likelihoods, calibration and every optimizer step.")


def odds_screen(weights, norm, offset):
    """Upper bound the two-versus-fourteen log odds at every possible input."""
    bias = np.tile(offset.astype(float), (1, 2))
    w = weights[:16].astype(float)*norm.astype(float)
    radius = np.sqrt(w.shape[1])
    result = -np.inf
    for state in range(8):
        outside = np.arange(16) % 8 != state
        b = bias[:, outside]
        both = []
        for tilt in (0., .25, 1.):
            logits = tilt*b
            log_q = logits-np.logaddexp.reduce(logits, axis=1, keepdims=True)
            q = np.exp(log_q)
            mean = q @ w[outside]
            constant = (q*(b-log_q)).sum(1)
            pair = [radius*np.linalg.norm(w[t]-mean, axis=1)+bias[:, t]-constant
                    for t in (state, state+8)]
            both.append(np.logaddexp(*pair))
        result = max(result, np.min(both, axis=0).max())
    return float(result)


def all_odds(training, seeds=SEEDS, arms=ARMS, visits=K):
    worst = 0.
    for s in seeds:
        base = training/str(s)
        paths = [base/"initial.npz", *(base/a/f"model_{g}.npz" for a in arms for g in range(1, visits+1))]
        for path in paths:
            with np.load(path, allow_pickle=False) as f:
                worst = max(worst, odds_screen(f["embedding.weight"], f["norm.weight"], f["offset"]))
    return worst


def first_screen(training):
    """Measure the override on its complete set of possible active first inputs."""
    span, odds, alias, smallest = 0., 0., 0., 1.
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
                    logits = net(x)[:, 0, :16].double()
                    raw = logits.numpy()
                    cdf = logits.log_softmax(-1).exp().numpy().cumsum(1)
                    cdf[:, -1] = 1.
                    for i, (tickets, high) in enumerate(zip(net.first[24:].tolist(), net.surface[24:].tolist())):
                        mid = centers(masses(tickets, high))
                        require(np.array_equal((mid[:, None] >= cdf[i]).sum(1), np.arange(16)),
                                "unreachable ticket")
                    require(np.isfinite(raw).all(), "first logits")
                    span = max(span, float(np.ptp(raw, axis=1).max()))
                    smallest = min(smallest, float(np.exp(raw-np.logaddexp.reduce(raw, axis=1)[:, None]).min()))
                    pair = np.logaddexp(raw[:, :8], raw[:, 8:])
                    best = pair.max(1)
                    pair[np.arange(40), pair.argmax(1)] = -np.inf
                    odds = max(odds, float((best-np.logaddexp.reduce(pair, axis=1)).max()))
    require(smallest > 1e-10, "ticket encoding precision")
    return {"span": span, "odds": odds, "alias_logit_bound": alias, "min_projected_probability": smallest}
