"""Rebuild public crossover decisions from vote counts and the two clean-run receipts."""

from collections import Counter
from fractions import Fraction as Q
import json

import numpy as np

from . import bind, counts, law, receipts

HERE = bind.HERE
RESULTS = HERE/"results"
VISIT = 78_185_785_982_976
PROBE = 4*61_440*3*3_181_387_776


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def check_evidence():
    require(bind.binding() == read(HERE/"lock.json"), "producer binding")
    manifests = receipts.matched(receipts.pinned())
    expected = {f"{s}.{ext}" for s in manifests for ext in ("txt", "json")}
    inventory = read(RESULTS/"manifest.json")
    require(inventory.keys() == expected and {p.name for p in RESULTS.iterdir()} ==
            expected | {"manifest.json"}, "released roster")
    for name, h in inventory.items():
        require(bind.digest(RESULTS/name) == h, "changed count archive")
    return manifests


def validate_record(r, s, h, blob):
    require(r["manifest"] == h and r["generator"] == s and r["counts"] == receipts.digest(blob),
            "unpaired training or probe")
    require(0 <= r["max_lp_delta"] < 1e-12 and 1 <= r["distinct_keys"] <= counts.GROUPS
            and r["probe_flops"] == PROBE, "sampling or probe debit")
    order = [(i, g) for i in "ABP" for g in range(1, 6)]
    for row, (i, g) in zip(r["visit"], order, strict=True):
        require((row["student"], row["g"]) == (i, g), "trajectory order")
        require(0 <= row["correct"] <= row["pseudo"] <= row["selected"] <= 768
                and row["pseudo"] == (0 if i == "P" else row["selected"]), "teaching census")
        require(len(row["by_arity"]) == 5 and all(0 <= good <= used for used, good in row["by_arity"])
                and list(map(sum, zip(*row["by_arity"], strict=True))) == [row["pseudo"], row["correct"]],
                "arity count")
        require(row["training_flops"] == VISIT and row["replay"] == (0 if g == 1 else 256)
                and row["hot"] == (768, 768, 384, 0, 0)[g-1]
                and row["rotated"] == 16*row["hot"], "visit debit")


def contributions(panels):
    """Integer counts. Winner and same-index columns use L units per group."""
    bad, good, matched, raw = {}, {}, {}, {}
    for i, (grade, left, right) in panels.items():
        wrong = grade != 0
        raw[i] = (~wrong).sum(1)
        matched[i] = law.matched(left, right, wrong)
        for j, votes in (("A", left), ("B", right)):
            bad[i+j], good[i+j] = law.wins(votes, wrong)
            require((matched[i] <= bad[i+j]).all(), "impossible matched selection")
            require((bad[i+j]+good[i+j] <= law.L).all(), "excess admission mass")
    return dict(wrong=bad, correct=good, same=matched, raw=raw)


def subtotals(tables, mask):
    return {key: int(x[mask].sum()) for key, x in tables.items()}


def teaching(rows):
    overall = {}
    for student in "ABP":
        visits = [v for row in rows for v in row["visit"] if v["student"] == student]
        total = {k: sum(v[k] for v in visits) for k in ("selected", "pseudo", "correct", "replay")}
        by_size = [list(map(sum, zip(*r, strict=True))) for r in
                   zip(*(v["by_arity"] for v in visits), strict=True)]
        overall[student] = dict(**total, by_arity=by_size)
    return overall


def report():
    manifests = check_evidence()
    rows, data, seed_totals = [], [], {}
    totals = {}
    for s, h in manifests.items():
        blob = (RESULTS/f"{s}.txt").read_bytes()
        record = read(RESULTS/f"{s}.json")
        validate_record(record, s, h, blob)
        rows.append(record)
        size, large, panels = counts.decode(blob)
        tables = contributions(panels)
        effects = law.effects(tables["wrong"])
        data.append({k: law.moments(x, law.BOUNDS[k]) for k, x in effects.items()})
        masks = {"all": size > 0, **{f"arity_{n}": size == n for n in range(4, 9)},
                 "small": large == 0, "one_large": large == 1}
        for name, mask in masks.items():
            bucket = totals.setdefault(name, dict(groups=0, **{key: Counter() for key in tables}))
            bucket["groups"] += int(mask.sum())
            for k, v in tables.items():
                counter = subtotals(v, mask)
                bucket[k].update(counter)
                if name == "all":
                    seed_totals.setdefault(str(s), {})[k] = counter
    estimates, decisions = law.assess(data)
    overall = totals["all"]
    for k, numerator in law.effects(overall["wrong"]).items():
        require(estimates[k]["mean"] == Q(numerator, law.UNIT*overall["groups"]), "effect sum")
    cost = sum(r["probe_flops"] + sum(v["training_flops"] for v in r["visit"]) for r in rows)
    require(cost == 56_293_765_907_742_720, "nominal total")
    return dict(registered=decisions, estimates=estimates, descriptive=totals, seeds=seed_totals,
                training=teaching(rows), flops_per_pass=cost, units_per_winner=law.L,
                worst_delta=max(r["max_lp_delta"] for r in rows),
                receipt=bind.digest(HERE/"receipts.json"), inventory=bind.digest(RESULTS/"manifest.json"))


def encode(obj):
    def fraction(x):
        if isinstance(x, Q):
            return str(x)
        raise TypeError(type(x))
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False, default=fraction)+"\n"


if __name__ == "__main__":
    print(encode(report()), end="")
