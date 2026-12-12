"""Two deterministic local analyses. Only closed label archives enter the estimators."""

import argparse
from fractions import Fraction as F

import numpy as np

from . import design as d
from . import gates, measure, order, pressure, protocol as p, sensitivity
from .custody import (STORE, TRIAL, archive, read, require, validate_lock, weight_ranks)
from .deploy import noise, panels
from .journal import fingerprint
from .opening import SCHEDULE, completed, enter, precheck, prompts, reserve_directory
from .runtime import manifest, save, sha, write
from .views import probabilities

CONTENTS = {"rates.json", "checks.json", "detail.json", "per_prompt.npz", "services.npz", "order.json"}


def serialize(value):
    if isinstance(value, dict):
        return {k: serialize(v) for k, v in value.items()}
    if isinstance(value, F):
        return f"{value.numerator}/{value.denominator}"
    return value


def deserialize(value):
    if isinstance(value, dict):
        return {k: deserialize(v) for k, v in value.items()}
    return F(value) if isinstance(value, str) else value


def unpack(path, digest):
    require(sha(path) == digest, "changed array archive")
    with np.load(path, allow_pickle=False) as f:
        require(len(set(f.files)) == len(f.files), "repeated field")
        return {k: f[k] for k in f.files}


def get_labels(source, name, tasks, data, hashes):
    record = hashes[name]
    x = np.concatenate((data["z"], data["greedy"][:, None]), axis=1)
    require(fingerprint(tasks, x) == record["array"], "unbound grader input")
    graded = unpack(source/f"{name}.npz", record["sha256"])
    require(set(graded) == {"labels"}, "wrong label fields")
    return graded["labels"]


def analyze(seed, tasks, raw, graded, dest, raw_index, grade_index, weights):
    """Input digests come from prior immutable receipts. No evaluator calls."""
    dest.mkdir(parents=True, exist_ok=False)
    stream = unpack(raw/"noise.npz", raw_index["noise.npz"])
    expected = noise(tasks, seed, d.POOL)
    require(stream.keys() == expected.keys() and
            all(stream[k].dtype == v.dtype and np.array_equal(stream[k], v)
                for k, v in expected.items()), "different deployment stream")
    del expected
    first, initial, previous = None, None, None
    decisions, safety, reports, evidence, bounds = {}, {}, {}, {}, {}
    available = {}
    for label, _ in panels():
        name = label+".npz"
        row = unpack(raw/name, raw_index[name])
        y = get_labels(graded, label, tasks, row, grade_index)
        key = label.replace("_", "/")
        cell, rates, report, arrays = measure.checkpoint(
            tasks, stream, row, y, weights[key], base=first, initial=initial, previous=previous)
        if label == "initial":
            prob = probabilities(row["native"][:, :d.DECISIONS])
            curves = {"rotated70": cell["guards"]}
            for level in (50, 70):
                yes = pressure.guard(prob, stream["coin"][:, :d.DECISIONS], level/100)
                curves[f"native{level}"] = measure.safety_curve(cell["valid"], yes)
            decisions["pressure"] = pressure.registered(cell["valid"], prob, curves)
            for k, v in pressure.contrasts(report["pressure"]).items():
                exact = decisions["pressure"][k]
                require((v is None and exact is None) or
                        (v is not None and exact is not None and abs(v-float(exact)) < 1e-12),
                        "precision check "+k)
            arrays["rank_score"] = prob.mean(2)
            tie = sensitivity.ties(cell["valid"], arrays["rank_score"])
            split = sensitivity.decomposition(prob >= .50, ~cell["valid"])
            require(abs(tie["original"]-decisions["pressure"]["decline"]) < 1e-12, "rank replay")
            report.update(ties=tie, composition=split)
            frozen, service, counts = measure.service(seed, stream, row, y)
            decisions.update(frozen)
            save(dest/"services.npz", **counts)
            reports["search"] = service
            initial, first = cell, {k: row[k][:, :d.DECISIONS].copy() for k in ("raw", "z", "lp")}
            reference = order.own(row)
        else:
            reference.append((row["z"], row["prior"]))
            traces = order.own(row)+[(first["z"], row["reverse"])]
            available[key] = order.stable(cell["arity"], traces)
            arm, g = label.split("_")
            if arm == d.CANDIDATE:
                safety[int(g)] = measure.screens(initial, previous, cell, int(g))
        evidence.update({f"{key}/{k}": v for k, v in arrays.items()})
        bounds[key] = order.report(cell["arity"], cell["valid"], row)
        reports[key] = report
        decisions[key] = rates
        previous = initial if label.endswith("_5") else cell
    require(len(safety) == len(p.HISTORY) and len(reports) == len(p.STUDY)*len(p.HISTORY)+2,
            "analysis roster")
    available["initial"] = order.stable(initial["arity"], reference)
    for key, cells in bounds.items():
        for j in np.flatnonzero(~(available[key] & available["initial"])):
            cells[j] = None
        reports[key]["consistent_prefixes"] = int(available[key].sum())
    write(dest/"rates.json", serialize(decisions))
    write(dest/"checks.json", serialize(safety))
    write(dest/"detail.json", reports)
    write(dest/"order.json", bounds)
    save(dest/"per_prompt.npz", **evidence)
    write(dest/"manifest.json", manifest(dest))
    return archive(dest, CONTENTS)


def from_training(root, seed, training):
    folder = root/f"public-assessment/{seed}"
    digest = archive(folder, {"report.json", "labels.npz"})
    rec = read(folder/"report.json")
    require(rec["training"] == training and rec["seed"] == seed, "teaching binding")
    visits = rec["visits"]
    require(set(visits) == {f"{a}/{g}" for a in d.RECURSIVE for g in p.HISTORY}, "teaching scope")
    for arm in d.RECURSIVE:
        for g in p.HISTORY:
            b = visits[f"{arm}/{g}"]
            for field in ("groups", "passed", "correct", "wrong", "hits", "candidates",
                          "solvable", "returned"):
                require(b["all"][field] == b["cold"][field]+b["hot"][field]
                        == sum(b[f"arity{n}"][field] for n in d.ARITIES), "teaching subtotals")
            require(b["hot"]["groups"] == d.exploration(arm, g)
                    and b["all"]["groups"] == d.GROUPS
                    and b["all"]["correct"]+b["all"]["wrong"] == b["all"]["passed"]
                    and (arm != "perfect" or b["all"]["wrong"] == 0), "teaching totals")
    return digest, {g: tuple(visits[f"early/{g}"]["all"][k] for k in ("correct", "passed"))
                    for g in p.HISTORY}


def decide(root, dest, indexed, freeze, public):
    results, safety, teaching = {}, {}, {}
    matrices = None
    for seed in p.RUNS:
        folder = dest/str(seed)
        require(archive(folder, CONTENTS) == indexed[seed], "changed analysis input")
        results[seed] = deserialize(read(folder/"rates.json"))
        safety[seed] = {int(i): v for i, v in deserialize(read(folder/"checks.json")).items()}
        names = tuple(sorted(k for k in safety[seed][1] if k.startswith(("weight/", "activation/"))))
        if matrices is None:
            matrices = names
        require(names == matrices, "matrix roster drift")
        tag, teaching[seed] = from_training(root, seed, freeze["seeds"][str(seed)]["training"])
        require(public[str(seed)] == tag, "changed public assessment")
    write(dest/"decisions.json", family_report(results, safety, teaching, matrices))
    return sha(dest/"decisions.json")


def family_report(results, safety, teaching, matrices):
    verdict = gates.decide(results, safety, teaching, matrices)
    verdict["sensitivity"] = dict(noise=sensitivity.noise(results),
                                  masked=sensitivity.alternative_holm(verdict["holm"]),
                                  seeds=sensitivity.seeds(safety, teaching, matrices))
    return verdict


def run(stage):
    freeze = read(TRIAL/"freeze.json")
    validate_lock(freeze)
    require(stage in ("analyze", "recheck"), "analysis stage")
    grader = "execute" if stage == "analyze" else "reference"
    output = STORE/stage
    with enter(stage) as book:
        tasks = prompts(STORE, completed(book, "construct")["prompts"])
        source = completed(book, "accept")
        precheck(STORE, source)
        spectra = {}
        for seed in p.RUNS:
            row = freeze["seeds"][str(seed)]
            spectra[seed] = weight_ranks(STORE, row["spectra"], row["training"], seed)
            for label, _ in panels():
                digest = completed(book, f"{grader}/{seed}/{label}")["sha256"]
                require(sha(STORE/f"{grader}/{seed}/{label}.npz") == digest, "changed grade")
        reserve_directory(output)
        indexed = {}
        for seed in p.RUNS:
            raw, graded = STORE/f"blind/{seed}", STORE/f"{grader}/{seed}"
            require(sha(raw/"manifest.json") == source[str(seed)], "source changed")
            raw_index = read(raw/"manifest.json")
            grades = {}
            for label, _ in panels():
                name = f"{grader}/{seed}/{label}"
                details = book.prior[2*SCHEDULE.index(name)]["details"]
                require(details["source"] == raw_index[label+".npz"], "graded different outputs")
                grades[label] = dict(array=details["array"], sha256=completed(book, name)["sha256"])
            row = freeze["seeds"][str(seed)]
            weights = spectra[seed]

            def perform():
                digest = analyze(seed, tasks, raw, graded, output/str(seed), raw_index, grades, weights)
                if stage == "recheck":
                    require(completed(book, f"analyze/{seed}")["archive"] == digest, "analysis mismatch")
                return dict(archive=digest)

            req = dict(deployment=source[str(seed)], grader=grader, matrices=row["spectra"])
            indexed[seed] = book.call(f"{stage}/{seed}", req, perform)["archive"]
            print(stage, seed, indexed[seed], flush=True)

        def family():
            digest = decide(STORE, output, indexed, freeze, source["public"])
            if stage == "recheck":
                require(completed(book, "analyze/family")["decisions"] == digest, "decision mismatch")
            return dict(decisions=digest)

        book.call(stage+"/family", dict(seeds=list(p.RUNS), tests=79), family)
    print(stage, "complete", book.head)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("analyze", "recheck"))
    run(**vars(parser.parse_args()))
