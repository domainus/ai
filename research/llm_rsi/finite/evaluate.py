"""Blind ten-generation scoring. Reuse the Cycle 1 probability and telemetry kernels."""

from fractions import Fraction
from time import perf_counter

import numpy as np

from ..evaluate import (
    control_scores, measures, probe, search_rows, stress, summarize, trained_eval,
)
from ..design import DECISIONS, WIDTHS
from ..exam import append, oracle_batch
from ..law import FIXED
from ..policy import F, HORIZON, Meter, deterministic, restore, rng, rollout
from ..records import digest, load, manifest, save, sha, write
from .design import ARMS, K

COMMITMENT = "5d3d91a8111550e01f338fa64f9e3696e53ae7612b1ef42e1037656ee60a583d"


def ladder(secret, log):
    append(log, "read_seed", expected=COMMITMENT)
    key = secret.read_bytes()
    if len(key) != 32 or digest(key) != COMMITMENT:
        raise ValueError("incorrect second ladder commitment")
    append(log, "construct_ladder", lengths=[7, 9, 10], count_per_length=21)
    stream = np.random.Generator(np.random.PCG64(int.from_bytes(key, "big")))
    rows = []
    for length in (7, 9, 10):
        seen = set()
        while len(seen) < 21:
            x = tuple(stream.integers(8, size=length).tolist())
            if x[-1] == 0 and x[-2] != 0 and x not in seen:
                rows.append(x)
                seen.add(x)
    return (np.array([x + (0,) * (HORIZON-len(x)) for x in rows], np.uint8),
            np.array([len(x) for x in rows], np.uint8))


def initial(model, seed, ops, lengths, log, identity, out):
    meter = Meter()
    draws = [rollout(model, ops, DECISIONS, rng("deploy", seed, j), meter) for j in range(K+1)]
    pool = {k: np.stack([block[k] for block in draws], axis=2) for k in draws[0]}
    del draws
    pool["kl"] = np.zeros_like(pool["entropy"])
    work = meter.report(len(ops) * DECISIONS * (K+1) * F)
    estimate, noise, scores, choices = control_scores(pool, ops, lengths, seed)
    with oracle_batch(log, identity, ops, lengths, pool["tokens"].reshape(len(ops), -1, HORIZON)) as batch:
        target, valid = batch
        truth = valid.reshape(estimate.shape)
        if not np.array_equal(truth, estimate):
            raise ValueError("verifier semantics differ from blind reference")
        first, arrays, ranks = probe(model, ops, lengths, target)
        search = search_rows(pool, truth, scores, choices, first, lengths, out, ranks)
        valid, single = truth[:, :, 0], scores[:, :, 0]
        base = {k: a[:, :, 0] for k, a in pool.items()}
        item = measures(valid=valid, scores=single, lengths=lengths, p=first["p"], first=first, **base)
        save(out / "initial.npz", **pool, **first, **arrays, **item, scores=scores, noise=noise, valid=truth)
        row = {"arm": "initial", "g": 0, "rungs": summarize({**first, **item}, lengths, valid, single),
               "stress": stress(valid, single, first["p"], FIXED, WIDTHS),
               "ranks": ranks, "all_search_work": work, "deployment_flops": len(ops)*DECISIONS*F}
        return [row, *search], first


@deterministic
def score_seed(training, dest, log, replica, seed, ops, lengths, *, arms=ARMS, generations=K):
    base, out = training / str(seed), dest / str(seed)
    out.mkdir()
    model = base / "initial.npz"
    net = restore(model)
    common = {"replica": replica, "seed": seed}
    start = perf_counter()
    rows, first = initial(net, seed, ops, lengths, log, dict(common, model=sha(model), arm="initial", g=0), out)
    times = [perf_counter() - start]
    for arm in arms:
        for g in range(1, generations+1):
            start = perf_counter()
            model = base / arm / f"model_{g}.npz"
            stats = load(base / arm / f"train_{g}.json")
            previous = Fraction(stats.get("selected_valid", 450), 900)
            identity = dict(common, model=sha(model), arm=arm, g=g)
            row = trained_eval(restore(model), net, ops, lengths, seed, arm, g, previous, first,
                               log, identity, out)
            row["training"] = stats
            rows.append(row)
            times.append(perf_counter() - start)
    write(out / "rows.json", rows)
    write(dest / f"timing_{seed}.json", times)
    write(dest / f"manifest_{seed}.json", manifest(out))
    print(f"scored replica={replica} seed={seed} checkpoints={len(times)}", flush=True)
