import json
from fractions import Fraction as Q

import numpy as np
import pytest

from research.llm_rsi.phase2.crossover import bind, capacity, counts, law, receipts, recount


def synthetic_release(root):
    (root/"lock.json").write_bytes((bind.HERE/"lock.json").read_bytes())
    lock = bind.digest(root/"lock.json")
    dest = root/"results"
    dest.mkdir()
    # Same marginal .025 risks, no common index except for the placebo.
    z = np.zeros((7680, 8), np.uint8)
    wrong = z.copy().ravel()+1
    teacher, other = z.copy(), z.copy()
    teacher[:192, 0] = other[192:384, 0] = 3
    options = {"0": (z, z), "A": (teacher, other), "B": (other, teacher), "P": (teacher, teacher)}
    tables = {i: counts.cell(wrong, a.ravel(), b.ravel()) for i, (a, b) in options.items()}
    arity, large = np.indices((5, 2, 768))[:2].reshape(2, -1)
    blob = counts.encode(arity+4, large, tables)
    processes = dict(log="", outputs={})
    for s in receipts.SEEDS:
        manifest = f"{s:064x}"
        for stage in ("start", "primary", "matched"):
            processes["log"] += f"{stage} {s} 2027-01-01T00:00:00Z\n"
        for stage in receipts.PASSES:
            processes["outputs"][f"{s}.{stage}"] = f"{s} {lock} {manifest} 1\n"
        visits = []
        for i in "ABP":
            for g, hot in enumerate([768, 768, 384, 0, 0], 1):
                visits.append(dict(student=i, g=g, pseudo=0, selected=0, correct=0, replay=256*(g>1),
                                   by_arity=[[0, 0]]*5, training_flops=recount.VISIT, hot=hot, rotated=16*hot))
        data = dict(manifest=manifest, generator=s, counts=receipts.digest(blob), max_lp_delta=0.,
                    distinct_keys=7000, probe_flops=recount.PROBE, visit=visits)
        (dest/f"{s}.json").write_text(json.dumps(data))
        (dest/f"{s}.txt").write_bytes(blob)
    processes["log"] += "complete 2027-01-01T00:00:00Z\n"
    (root/"receipts.json").write_text(json.dumps(processes))
    inventory = {p.name: bind.digest(p) for p in dest.iterdir()}
    (dest/"manifest.json").write_text(json.dumps(inventory))


def test_full_public_recount(tmp_path, monkeypatch):
    synthetic_release(tmp_path)
    monkeypatch.setattr(receipts, "HERE", tmp_path)
    monkeypatch.setattr(recount, "HERE", tmp_path)
    monkeypatch.setattr(recount, "RESULTS", tmp_path/"results")
    report = recount.report()
    assert report["estimates"]["D"]["mean"] == Q(1, 40)
    assert json.loads(recount.encode(report))["registered"]["D"]["margin"] == "1/50"
    all_groups = report["descriptive"]["all"]
    assert all_groups["groups"] == 122_880
    assert all_groups["same"] == {"0": 0, "A": 0, "B": 0, "P": 192*16*law.L}
    assert report["training"]["A"]["replay"] == 16*4*256
    for k in ("arity_4", "arity_8"):
        assert report["descriptive"][k]["groups"] == 24_576
    assert len(report["seeds"]) == 16
    result = capacity.report()
    assert result["decision"] == "missed" and result["wins"] == 0
    for rows in result["cohorts"].values():
        assert all(row["groups"] == 24576 and row["upper"] == 1 for row in rows.values())
    (recount.RESULTS/"3102.txt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="changed count archive"):
        recount.report()
