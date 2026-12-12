"""Post-freeze evaluation. Search sees grades, independently scored after proposals freeze."""

from fractions import Fraction
from time import perf_counter

import numpy as np
import torch

from .design import DECISIONS, LENGTHS, SEARCH, TRAINED, WIDTHS, channel_for
from .exam import oracle_batch
from .law import FIXED, PERFECT, winner
from .metrics import (
    alias_metrics, covered, density_adjustment, discoveries, distinct_fraction, grade_counts, numerators, pass_variance, quality,
    rank_envelope, spectrum,
)
from .policy import BUDGET, F, HORIZON, Meter, active, deterministic, inputs, restore, rng, rollout
from .public import check_transitions, choose, grades
from .records import load, manifest, save, sha, write


def at_index(a, index):
    return a[np.arange(len(index))[:, None], np.arange(index.shape[1]), index]


@torch.no_grad()
def greedy_path(net, ops):
    x = torch.from_numpy(ops.astype(np.int64) * 8)
    tokens = np.empty_like(ops)
    for j in range(HORIZON):
        if j:
            x[:, j] += torch.from_numpy(tokens[:, j - 1] % 8)
        tokens[:, j] = net(x[:, :j + 1])[:, -1, :16].argmax(-1).numpy()
    return tokens


@torch.no_grad()
def probe(net, ops, lengths, target):
    """Teacher-forced diagnostic on valid prefixes, never on the optimization path."""
    x = inputs(ops, target)
    mask = active(lengths)
    activations, logits = [], []

    def collect(_layer, _args, out):
        activations.append(out[:, -1].numpy().copy())

    handle = net.norm.register_forward_hook(collect)
    try:
        for j in range(HORIZON):
            logits.append(net(x[:, :j + 1])[:, -1, :16].double())
    finally:
        handle.remove()
    logits = torch.stack(logits, dim=1)
    dist = logits.softmax(-1).numpy()
    valid_aliases = (np.arange(16) % 8 == target[..., None])
    aliases = dist[valid_aliases].reshape(*target.shape, 2)
    p = np.where(mask, aliases.sum(-1), 1.).prod(axis=1)
    h, normalized = alias_metrics(aliases, mask)
    matrix = np.stack(activations, axis=1)
    path = greedy_path(net, ops)
    items = {"p": p, "upper": rank_envelope(logits.numpy(), target, mask),
             "greedy": ((path % 8 == target) | ~mask).all(-1),
             "alias_entropy": h, "alias_diversity": normalized}
    arrays = {"greedy_tokens": path, "path_logits": logits.numpy(), "activations": matrix, "aliases": aliases}
    weight_ranks = {}
    for name, w in net.named_parameters():
        if w.ndim == 2:
            arrays["s_" + name], weight_ranks[name] = spectrum(w.numpy())
    act_ranks = {}
    for rung, rows in rungs(lengths):
        key = "s_activations_" + rung
        arrays[key], act_ranks[rung] = spectrum(matrix[rows][mask[rows]])
    if np.any(p - items["upper"] > 1e-10) or np.any((p <= 0) | (p >= 1)):
        raise ValueError("path probability outside the numeric or rank envelope")
    return items, arrays, {"weights": weight_ranks, "activations": act_ranks}


def rungs(lengths):
    yield "all", np.ones(len(lengths), dtype=bool)
    for t in np.unique(lengths):
        yield str(t), lengths == t


def bounded_gap(p, n, channel, approximate):
    """Evaluate the registered cutoff exactly if floating point could change the decision."""
    if abs(abs(approximate) - .1) > 1e-10:
        return abs(approximate) <= .1
    total = Fraction(0)
    for x in p:
        q, a = winner(Fraction(float(x)), n, channel)
        total += a - q
    return abs(total) * 10 <= len(p)


def stress(valid, scores, p, channel, widths):
    """Disjoint groups within each width, reused between widths. No target-dependent choices."""
    result = {}
    for n in widths:
        m = valid.shape[1] // n
        blocks = scores[:, :m*n].reshape(len(p), m, n)
        truth = valid[:, :m*n].reshape(len(p), m, n)
        for rule, v in [("rank", channel), ("cap", channel.capped())]:
            idx = choose(blocks, cap=rule == "cap")
            q, a = winner(p, n, v.floating())
            stat = grade_counts(at_index(truth, idx), at_index(blocks, idx))
            stat.update(predicted_accuracy=float(q.mean()), predicted_acceptance=float(a.mean()),
                        predicted_gap=float((a - q).mean()), groups=len(p) * m)
            stat["bounded"] = bounded_gap(p, n, v, stat["predicted_gap"])
            result[f"{rule}_{n}"] = stat
    return result


def measures(tokens, valid, scores, lengths, p, first, *, logp, entropy, kl):
    mask = active(lengths)[:, None, :]
    item = quality(valid, p)
    item["unique"] = distinct_fraction(tokens, valid, lengths)
    item["mean_token_entropy"] = (entropy * mask).sum((1, 2)) / (lengths.astype(float) * DECISIONS)
    item["path_kl"] = (kl * mask).sum(2).mean(1)
    item["surprisal"] = -(logp * mask).sum(2).mean(1)
    orig = covered(first["p"])
    item["new"] = (item["coverage"] > 0) & ~orig
    item["lost"] = (item["coverage"] == 0) & orig
    item["certified"] = ((discoveries(first["upper"]) < .5 - 1e-6) &
                         (item["exact@64"] >= .5 + 1e-6))
    item["initial_greedy_wrong"] = ~first["greedy"]
    return item


def summarize(items, lengths, valid, scores):
    out = {}
    for key, rows in rungs(lengths):
        row = {k: float(v[rows].mean()) for k, v in items.items()}
        row.update(grade_counts(valid[rows], scores[rows]))
        row["items"] = int(rows.sum())
        row["numerators"] = numerators(items["successes"][rows], items["coverage"][rows])
        row["pass64_sampling_se"] = float(np.sqrt(pass_variance(items["exact@1"][rows],
                                                                DECISIONS, 64).sum()) / rows.sum())
        row["per_item_covered"] = "".join("1" if x else "0" for x in items["coverage"][rows])
        wrong = rows & items["initial_greedy_wrong"]
        row["pass64_initial_greedy_wrong"] = float(items["pass@64"][wrong].mean()) if wrong.any() else None
        out[key] = row
    return out


def control_scores(pool, ops, lengths, seed):
    """Freeze all inference-only choices using local transition checks and noisy grades."""
    count = len(ops)
    estimate = check_transitions(ops, lengths, pool["tokens"].reshape(count, -1, HORIZON))
    estimate = estimate.reshape(count, DECISIONS, -1)
    noise = rng("search-grades", seed).random(estimate.shape)
    # The width-one draw and score coincide with the initial model's sample.
    noise[:, :, 0] = rng("eval-grades", seed).random(estimate.shape[:2])
    ranked = grades(estimate, noise, FIXED)
    choices = {}
    for arm in SEARCH:
        scores = estimate.astype(np.uint8) if arm == "search_perfect" else ranked
        for g in range(1, estimate.shape[2]):
            choices[arm, g] = choose(scores[:, :, :g + 1], cap=arm == "search_cap")
    return estimate, noise, ranked, choices


def search_rows(pool, truth, ranked, choices, first, lengths, out, ranks):
    records = []
    for (arm, g), index in choices.items():
        n = g + 1
        valid = at_index(truth, index)
        scores = valid.astype(np.uint8) if arm == "search_perfect" else at_index(ranked, index)
        channel = {"search_perfect": PERFECT, "search_cap": FIXED.capped(), "search_rank": FIXED}[arm]
        p = first["p"]
        if arm == "search_perfect":
            log_miss = n * np.log1p(-p)
            miss, q = np.exp(log_miss), -np.expm1(log_miss)
            right, wrong = np.log(q / p), log_miss - np.log1p(-p)
            delta = np.where(valid, right[:, None], wrong[:, None])
            exact_kl = q * right + miss * wrong
        else:
            q, _ = winner(p, n, channel.floating())
            delta = density_adjustment(valid, p, q)
            exact_kl = q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p))
        selected = {key: at_index(x, index) for key, x in pool.items()}
        item = measures(selected["tokens"], valid, scores, lengths, q, first,
                        logp=selected["logp"], entropy=pool["entropy"][:, :, 0], kl=pool["kl"][:, :, 0])
        # Conditional winner density equals the proposal density times a class-constant ratio.
        item["selected_surprisal"] = item["surprisal"] - delta.mean(1)
        item["selected_kl"] = delta.mean(1)
        item["selected_kl_exact"] = exact_kl
        # New discoveries under search do not count as a new model's certification.
        item.pop("certified")
        save(out / f"{arm}_{g}.npz", **item, index=index, log_density_ratio=delta)
        records.append({"arm": arm, "g": g, "rungs": summarize(item, lengths, valid, scores),
                        "ranks": ranks, "deployment_flops": n * len(lengths) * DECISIONS * F,
                        "verifications": n * len(lengths) * DECISIONS})
    return records


def initial_eval(net, ops, lengths, seed, log, identity, out):
    meter = Meter()
    blocks = [rollout(net, ops, DECISIONS, rng("deploy", seed, j), meter)
              for j in range(len(LENGTHS) + 1)]
    pool = {k: np.stack([block[k] for block in blocks], axis=2) for k in blocks[0]}
    pool["kl"] = np.zeros_like(pool["entropy"])
    del blocks
    work = meter.report(len(ops) * DECISIONS * (len(LENGTHS) + 1) * F)
    estimate, noise, ranked, choices = control_scores(pool, ops, lengths, seed)
    tokens = pool["tokens"].reshape(len(ops), -1, HORIZON)
    with oracle_batch(log, identity, ops, lengths, tokens) as (target, good):
        truth = good.reshape(estimate.shape)
        if not np.array_equal(estimate, truth):
            raise ValueError("local transition check disagrees with independent oracle")
        first, arrays, ranks = probe(net, ops, lengths, target)
        records = search_rows(pool, truth, ranked, choices, first, lengths, out, ranks)
        valid, scores = truth[:, :, 0], ranked[:, :, 0]
        base = {k: x[:, :, 0] for k, x in pool.items()}
        item = measures(valid=valid, scores=scores, lengths=lengths, p=first["p"], first=first, **base)
        save(out / "initial.npz", **pool, **first, **arrays, **item, scores=ranked, noise=noise, valid=truth)
        initial = {"arm": "initial", "g": 0, "rungs": summarize({**first, **item}, lengths, valid, scores),
                   "stress": stress(valid, scores, first["p"], FIXED, WIDTHS),
                   "ranks": ranks, "all_search_work": work, "deployment_flops": len(ops) * DECISIONS * F}
        return [initial, *records], first


def trained_eval(net, reference, ops, lengths, seed, arm, g, previous, first, log, identity, out):
    meter = Meter()
    samples = rollout(net, ops, DECISIONS, rng("deploy", seed, 0), meter, reference=reference)
    work = meter.report(len(ops) * DECISIONS * F)
    estimate = check_transitions(ops, lengths, samples["tokens"])
    noise = rng("eval-grades", seed).random(estimate.shape)
    channel = channel_for(arm, previous)
    scores = grades(estimate, noise, channel)
    with oracle_batch(log, identity, ops, lengths, samples["tokens"]) as (target, valid):
        if not np.array_equal(estimate, valid):
            raise ValueError("local transition check disagrees with independent oracle")
        path, arrays, ranks = probe(net, ops, lengths, target)
        item = measures(valid=valid, scores=scores, lengths=lengths, p=path["p"], first=first, **samples)
        save(out / f"{arm}_{g}.npz", **samples, **path, **arrays, **item,
             scores=scores, noise=noise, valid=valid)
        return {"arm": arm, "g": g, "rungs": summarize({**path, **item}, lengths, valid, scores),
                "stress": stress(valid, scores, path["p"], channel, (8, 64)),
                "ranks": ranks, "deployment": work, "deployment_flops": g * BUDGET + work["flops"],
                "next_d": float(channel.d), "next_f": float(channel.f)}


@deterministic
def score_seed(training, dest, log, replica, seed, ops, lengths, *, arms=TRAINED, schedule=LENGTHS):
    """All oracle calls are batched by frozen checkpoint and named before scoring."""
    folder, out = training / str(seed), dest / str(seed)
    out.mkdir()
    initial = folder / "initial.npz"
    ref = restore(initial)
    common = {"replica": replica, "seed": seed}
    start = perf_counter()
    rows, first = initial_eval(ref, ops, lengths, seed, log, dict(common, model=sha(initial),
                               arm="initial", g=0), out)
    times = [perf_counter() - start]
    for arm in arms:
        for g in range(1, len(schedule) + 1):
            start = perf_counter()
            name = folder / arm / f"model_{g}.npz"
            stats = load(folder / arm / f"train_{g}.json")
            previous = Fraction(stats.get("selected_valid", 450), 900)
            identity = dict(common, model=sha(name), arm=arm, g=g)
            row = trained_eval(restore(name), ref, ops, lengths, seed, arm, g, previous, first,
                               log, identity, out)
            row["training"] = stats
            rows.append(row)
            times.append(perf_counter() - start)
    write(out / "rows.json", rows)
    write(dest / f"timing_{seed}.json", times)
    write(dest / f"manifest_{seed}.json", manifest(out))
    print(f"scored replica={replica} seed={seed} checkpoints={len(times)}", flush=True)
