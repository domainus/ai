"""Evaluate fixed proposals and choices. A Study owns the journal and replicas."""

from dataclasses import dataclass
from time import perf_counter
from types import ModuleType
from typing import Callable

import numpy as np

from ..admission.evaluate import WIDTHS, audit_path, freeze_choices
from ..dependence.evaluate import selected_rows, stress
from ..dependence.panels import M, channel, decide, observe, panel
from ..design import DECISIONS
from ..evaluate import measures, summarize
from ..metrics import grade_counts
from ..policy import BUDGET, F, HORIZON, Meter, deterministic, restore, rng, rollout
from ..records import load, manifest, save, sha, write


@dataclass(frozen=True)
class Examiner:
    design: ModuleType
    tag: str
    valid_programs: Callable
    oracle_batch: Callable
    audit_training: Callable

    def initial(self, net, seed, ops, lengths, log, identity, out):
        meter = Meter()
        blocks = [rollout(net, ops, DECISIONS, rng(f"{self.tag}-deploy", seed, j), meter) for j in range(self.design.K+1)]
        pool = {k: np.stack([b[k] for b in blocks], axis=2) for k in blocks[0]}
        del blocks
        pool["kl"] = np.zeros_like(pool["entropy"])
        work = meter.report((self.design.K+1)*len(ops)*DECISIONS*F)
        tokens = pool["tokens"].reshape(len(ops), -1, HORIZON)
        local = self.valid_programs(ops, lengths, tokens).reshape(len(ops), DECISIONS, self.design.K+1)
        base_noise = panel(local[:, :, 0], self.design.INITIAL_COUNT, rng(f"{self.tag}-eval-grades", seed))
        extra_noise = panel(local[:, :, 1:], self.design.INITIAL_COUNT, rng(f"{self.tag}-search", seed))
        noise = {key: np.concatenate((x[:, :, None], extra_noise[key]), axis=2) for key, x in base_noise.items()}
        scores = {"perfect": local.astype(np.uint8)}
        for arm in self.design.SEARCH:
            rule = self.design.deploy(arm)
            if rule == "perfect":
                continue
            scores[rule], used = decide(rule, noise)
            if used is not None:
                noise["first_decision"] = used
        indexes = {(arm, g): scores[self.design.deploy(arm)][:, :, :g+1].argmax(-1)
                   for arm in self.design.SEARCH for g in range(1, self.design.K+1)}
        stress_choice = {r: freeze_choices(x[:, :, 0], WIDTHS) for r, x in scores.items()}
        with self.oracle_batch(log, identity, ops, lengths, tokens) as (target, good):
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
                 **{f"index_{rule}_{n}": x for rule, sel in stress_choice.items() for n, x in sel.items()})
            row = {"arm": "initial", "g": 0, "ranks": ranks, "all_search_work": work,
                   "checks": valid.size, "grade_draws": valid.size*M,
                   "all_search_checks": local.size, "all_search_grades": local.size*M,
                   "rungs": summarize({**first, **item}, lengths, valid, raw),
                   "early_calls": float(noise["first_decision"][:, :, 0].mean()),
                   "proposal": {r: grade_counts(valid, x[:, :, 0]) for r, x in scores.items()},
                   "stress": {r: stress(valid, first["p"], x[:, :, 0], stress_choice[r], channel(r))
                              for r, x in scores.items()}, "deployment_flops": len(ops)*DECISIONS*F}
            return [row, *search], first

    def trained(self, net, ref, seed, arm, g, stats, first, ops, lengths, log, identity, out):
        meter = Meter()
        sample = rollout(net, ops, DECISIONS, rng(f"{self.tag}-deploy", seed, 0), meter, reference=ref)
        work = meter.report(len(ops)*DECISIONS*F)
        local = self.valid_programs(ops, lengths, sample["tokens"])
        count = stats.get("selected_valid", self.design.INITIAL_COUNT)
        rule = self.design.deploy(arm)
        grades, noise = observe(rule, local, count, rng(f"{self.tag}-eval-grades", seed))
        choices = freeze_choices(grades, (8, 64))
        with self.oracle_batch(log, identity, ops, lengths, sample["tokens"]) as (target, valid):
            if not np.array_equal(local, valid):
                raise ValueError("disagreement on trained trajectories")
            path, arrays, ranks = audit_path(net, ops, lengths, target)
            item = measures(valid=valid, scores=grades, lengths=lengths, p=path["p"], first=first, **sample)
            save(out/f"{arm}_{g}.npz", **sample, **noise, **path, **arrays, **item, valid=valid, scores=grades,
                 **{f"index_{n}": idx for n, idx in choices.items()})
            return {"arm": arm, "g": g, "ranks": ranks, "training": stats, "deployment": work,
                    "checks": valid.size, "grade_draws": 0 if rule == "perfect" else valid.size*M,
                    "early_calls": float(noise["first_decision"].mean()) if "first_decision" in noise else None,
                    "rungs": summarize({**path, **item}, lengths, valid, grades),
                    "stress": stress(valid, path["p"], grades, choices, channel(rule, count)),
                    "deployment_flops": g*BUDGET+work["flops"]}

    @deterministic
    def score_seed(self, training, dest, log, replica, seed, ops, lengths, *, arms=None, generations=None):
        arms = self.design.ARMS if arms is None else arms
        generations = self.design.K if generations is None else generations
        base, out = training / str(seed), dest / str(seed)
        out.mkdir()
        original = base / "initial.npz"
        ref = restore(original)
        common = {"replica": replica, "seed": seed}
        start = perf_counter()
        rows, first = self.initial(ref, seed, ops, lengths, log,
                              dict(common, model=sha(original), arm="initial", g=0), out)
        times = [perf_counter()-start]
        for arm in arms:
            for g in range(1, generations+1):
                start = perf_counter()
                path = base/arm/f"model_{g}.npz"
                stats = load(base/arm/f"train_{g}.json")
                identity = dict(common, model=sha(path), arm=arm, g=g)
                rows.append(self.trained(restore(path), ref, seed, arm, g, stats, first,
                                    ops, lengths, log, identity, out))
                self.audit_training(rows[-1], base/arm/f"examples_{g}.npz")
                times.append(perf_counter()-start)
        write(out/"rows.json", rows)
        write(dest/f"timing_{seed}.json", times)
        write(dest/f"manifest_{seed}.json", manifest(out))
        print(f"scored {self.tag} replica={replica} seed={seed} checkpoints={len(times)}", flush=True)
