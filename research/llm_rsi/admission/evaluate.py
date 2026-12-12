"""Blind post-freeze inference and scoring. All selections precede reference evaluation."""

from time import perf_counter

import numpy as np

from ..design import DECISIONS
from ..evaluate import at_index, bounded_gap, measures, probe, summarize
from ..law import winner
from ..metrics import grade_counts
from ..policy import BUDGET, F, HORIZON, Meter, active, deterministic, restore, rng, rollout
from ..records import load, manifest, save, sha, write
from .design import ARMS, INITIAL_COUNT, K, SEARCH
from .exam import oracle_batch
from .panels import channel, draw, observe, rule_name
from .public import valid_programs

WIDTHS = (2, 8, 10, 64)


def audit_path(net, ops, lengths, target):
    items, arrays, ranks = probe(net, ops, lengths, target)
    weights = arrays["aliases"]
    conditional = weights / weights.sum(-1, keepdims=True)
    collision = (conditional**2).sum(-1)
    items["collision_fraction"] = np.where(active(lengths), .5 / collision, 1.).prod(axis=1)
    return items, arrays, ranks


def groups(x, n):
    return x[:, :x.shape[1]//n*n].reshape(len(x), -1, n)


def freeze_choices(scores, widths):
    return {n: groups(scores, n).argmax(-1) for n in widths}


def stress(truth, p, scores, choices, v):
    result = {}
    for n, index in choices.items():
        valid = at_index(groups(truth, n), index)
        grade = at_index(groups(scores, n), index)
        q, a = winner(p, n, v.floating())
        gap = float((a-q).mean())
        stats = grade_counts(valid, grade)
        stats.update(groups=valid.size, predicted_accuracy=float(q.mean()),
                     predicted_acceptance=float(a.mean()), predicted_gap=gap, bounded=bounded_gap(p, n, v, gap))
        if n == 8:
            bins = {"low": p < .1009974882, "high": p > .1009974883,
                    "boundary": (p >= .1009974882) & (p <= .1009974883)}
            stats["strata"] = {key: {"items": int(mask.sum()), "hits": int(valid[mask].sum()),
                                     "groups": valid[mask].size, "expected_hits": float(q[mask].sum()*valid.shape[1])}
                               for key, mask in bins.items()}
        result[str(n)] = stats
    return result


def selected_rows(pool, valid, grade, choices, first, lengths, out, ranks):
    rows = []
    p = first["p"]
    for (arm, g), idx in choices.items():
        rule, n = rule_name(arm), g+1
        good = at_index(valid, idx)
        scores = at_index(grade[rule], idx)
        if rule == "perfect":
            log_miss = n*np.log1p(-p)
            q = -np.expm1(log_miss)
            miss = np.exp(log_miss)
        else:
            q, _ = winner(p, n, channel(rule).floating())
            miss = 1-q
            log_miss = np.log1p(-q)
        right, wrong = np.log(q/p), log_miss-np.log1p(-p)
        delta = np.where(good, right[:, None], wrong[:, None])
        item = measures(at_index(pool["tokens"], idx), good, scores, lengths, q, first,
                        logp=at_index(pool["logp"], idx), entropy=pool["entropy"][:, :, 0],
                        kl=pool["kl"][:, :, 0])
        item.update(selected_surprisal=item["surprisal"]-delta.mean(-1),
                    selected_kl=delta.mean(-1), selected_kl_exact=q*right+miss*wrong)
        item.pop("certified")
        for key in ("alias_entropy", "alias_diversity", "collision_fraction"):
            item[key] = first[key]  # Within the valid class, selection is uniform over proposal draws.
        save(out/f"{arm}_{g}.npz", **item, index=idx, log_density_ratio=delta)
        count = n*len(lengths)*DECISIONS
        rows.append({"arm": arm, "g": g, "rungs": summarize(item, lengths, good, scores),
                     "ranks": ranks, "deployment_flops": count*F, "checks": count,
                     "grade_draws": 0 if rule == "perfect" else count*25})
    return rows


def initial(net, seed, ops, lengths, log, identity, out):
    meter = Meter()
    blocks = [rollout(net, ops, DECISIONS, rng("c3-deploy", seed, j), meter) for j in range(K+1)]
    pool = {k: np.stack([b[k] for b in blocks], axis=2) for k in blocks[0]}
    del blocks
    pool["kl"] = np.zeros_like(pool["entropy"])
    work = meter.report((K+1)*len(ops)*DECISIONS*F)
    tokens = pool["tokens"].reshape(len(ops), -1, HORIZON)
    local = valid_programs(ops, lengths, tokens).reshape(len(ops), DECISIONS, K+1)
    noise = draw(rng("c3-search", seed), local.shape)
    for key, x in draw(rng("c3-eval-grades", seed), local.shape[:2]).items():
        noise[key][:, :, 0] = x
    rules = [rule_name(arm) for arm in SEARCH] + ["iid5"]
    scores = {r: observe(r, local, INITIAL_COUNT, noise) for r in rules}
    indexes = {(arm, g): scores[rule_name(arm)][:, :, :g+1].argmax(-1)
               for arm in SEARCH for g in range(1, K+1)}
    stress_choice = {r: freeze_choices(x[:, :, 0], WIDTHS) for r, x in scores.items()}
    with oracle_batch(log, identity, ops, lengths, tokens) as (target, good):
        truth = good.reshape(local.shape)
        if not np.array_equal(local, truth):
            raise ValueError("disagreement on initial trajectories")
        first, arrays, ranks = audit_path(net, ops, lengths, target)
        search = selected_rows(pool, truth, scores, indexes, first, lengths, out, ranks)
        valid, raw = truth[:, :, 0], scores["rank"][:, :, 0]
        base = {k: v[:, :, 0] for k, v in pool.items()}
        item = measures(valid=valid, scores=raw, lengths=lengths, p=first["p"], first=first, **base)
        save(out/"initial.npz", **pool, **noise, **first, **arrays, **item, valid=truth,
             **{"grades_"+r: x for r, x in scores.items()},
             **{f"index_{rule}_{n}": x for rule, choices in stress_choice.items() for n, x in choices.items()})
        row = {"arm": "initial", "g": 0, "ranks": ranks, "all_search_work": work,
               "rungs": summarize({**first, **item}, lengths, valid, raw),
               "proposal": {r: grade_counts(valid, x[:, :, 0]) for r, x in scores.items()},
               "stress": {r: stress(valid, first["p"], x[:, :, 0], stress_choice[r], channel(r))
                          for r, x in scores.items()}, "deployment_flops": len(ops)*DECISIONS*F}
        return [row, *search], first


def trained(net, ref, seed, arm, g, stats, first, ops, lengths, log, identity, out):
    meter = Meter()
    sample = rollout(net, ops, DECISIONS, rng("c3-deploy", seed, 0), meter, reference=ref)
    work = meter.report(len(ops)*DECISIONS*F)
    local = valid_programs(ops, lengths, sample["tokens"])
    noise = {} if arm == "perfect" else draw(rng("c3-eval-grades", seed), local.shape)
    count = stats.get("selected_valid", INITIAL_COUNT)
    grades = observe(arm, local, count, noise)
    choices = freeze_choices(grades, (8, 64))
    with oracle_batch(log, identity, ops, lengths, sample["tokens"]) as (target, valid):
        if not np.array_equal(local, valid):
            raise ValueError("disagreement on trained trajectories")
        path, arrays, ranks = audit_path(net, ops, lengths, target)
        item = measures(valid=valid, scores=grades, lengths=lengths, p=path["p"], first=first, **sample)
        save(out/f"{arm}_{g}.npz", **sample, **noise, **path, **arrays, **item, valid=valid, scores=grades,
             **{f"index_{n}": idx for n, idx in choices.items()})
        return {"arm": arm, "g": g, "ranks": ranks, "training": stats, "deployment": work,
                "rungs": summarize({**path, **item}, lengths, valid, grades),
                "stress": stress(valid, path["p"], grades, choices, channel(arm, count)),
                "deployment_flops": g*BUDGET+work["flops"]}


@deterministic
def score_seed(training, dest, log, replica, seed, ops, lengths, *, arms=ARMS, generations=K):
    base, out = training / str(seed), dest / str(seed)
    out.mkdir()
    original = base / "initial.npz"
    ref = restore(original)
    common = {"replica": replica, "seed": seed}
    start = perf_counter()
    rows, first = initial(ref, seed, ops, lengths, log,
                          dict(common, model=sha(original), arm="initial", g=0), out)
    times = [perf_counter()-start]
    for arm in arms:
        for g in range(1, generations+1):
            start = perf_counter()
            path = base/arm/f"model_{g}.npz"
            stats = load(base/arm/f"train_{g}.json")
            identity = dict(common, model=sha(path), arm=arm, g=g)
            rows.append(trained(restore(path), ref, seed, arm, g, stats, first,
                                ops, lengths, log, identity, out))
            times.append(perf_counter()-start)
    write(out/"rows.json", rows)
    write(dest/f"timing_{seed}.json", times)
    write(dest/f"manifest_{seed}.json", manifest(out))
    print(f"scored C3 replica={replica} seed={seed} checkpoints={len(times)}", flush=True)
