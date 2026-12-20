"""Check the public 54J summaries. No Qwen cache or solver run needed."""
from hashlib import sha256
from math import comb
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def budget(work, n, h):
    """A successful cover needs h assignments. A timeout consumes the cap."""
    wins, paid = work[:2]
    assert 0 <= wins <= n and (2*n-wins)*h <= paid <= 2*n*h


def grades(data):
    """Reconstruct all updates from the candidate measurements and noise."""
    e = np.eye(7)[0]
    rules = {"g0": e}
    state = dict.fromkeys(("live", "wins", "anchor", "flat", "early"), e)
    pairs = []
    assert len(data["visits"]) == 6
    for g, row in enumerate(data["visits"], 1):
        m = row["measurements"]
        z = np.array(row["noise"])
        assert z.shape == (8, 7)
        for name, x in state.items():
            a = row["arms"][name]
            base = e if name == "flat" else x
            assert sha256(base.tobytes()).hexdigest() == a["start"]
            trial = m[a["start"]]
            assert trial["trials"] == 16*40*2
            v = np.array(trial["trial"])
            assert v.shape == (16, 7) and (v[:, 1] == 0).all()
            assert abs(80*v[:, 0].sum()-trial["work"][0]) < 1.e-7
            budget(trial["work"], trial["trials"], 116)
            assert abs(116*(32-v[:, 2].sum())*80-trial["work"][1]) < 1.e-6
            d = v[::2]-v[1::2]
            jac = sum(np.outer(y, u) for y, u in zip(d, z, strict=True))/(8*.68)
            np.testing.assert_allclose(jac, a["jac"], atol=1.e-13)

            def step(grader):
                tangent = (np.eye(7)-np.outer(x, x))@(jac.T@grader)
                norm = np.linalg.norm(tangent)
                after = x if norm < 1.e-12 else x+.45*tangent/(np.sqrt(g)*norm)
                return after/np.linalg.norm(after)

            grade = e if name in ("wins", "flat") else x
            if name == "early" and g > 2:
                grade = rules["g2"]
            if name == "anchor":
                grade = (x+e)/np.linalg.norm(x+e)
            np.testing.assert_allclose(grade, a["grade"], atol=1.e-13)
            np.testing.assert_allclose(step(grade), a["after"], atol=1.e-13)
            if name == "live":
                pairs.append(np.column_stack((d@grade, d[:, 0])))
                rules[f"g{g}"] = np.array(a["after"])
                if g in (3, 5, 6):
                    rules["ext"+str(g)] = step(e)
                    rules["lag"+str(g)] = step(rules[f"g{g-2}"])
            state[name] = np.array(a["after"])

    del state["live"]
    rules.update(state)
    assert rules.keys() == data["rules"].keys()
    for name, rule in rules.items():
        np.testing.assert_allclose(rule, data["rules"][name], atol=1.e-13)
    return np.stack(pairs)


def rates(masks):
    return np.array([[1-comb(16-a.bit_count(), k)/comb(16, k) for k in (1, 4, 16)]
                     for a in masks])


def gate(data, scores):
    """Apply the public thresholds independently, using the block rates."""
    controls = {"wins", "early", "flat", "anchor", "left", "proof", "fast",
                "numeric", "direct", "g0", "g1", "deep", "raw", "skip", "blend", "tuned"}
    temps = {"g0", "wins", "left", "numeric", "deep", "raw", "blend", "tuned"}
    controls.update(n+t for n in temps for t in ("_soft", "_hard"))
    expected = controls | {"extra", "g6_soft", "g6_hard", *(f"g{i}" for i in range(7)),
                           *(f"{j}{i}" for j in ("lag", "ext") for i in (3, 5, 6))}
    assert scores.keys() == expected
    mean = {k: s.mean(0) for k, s in scores.items()}
    live = [mean[f"g{i}"][0] for i in range(7)]
    records = [i for i in range(1, 7) if live[i] >= max(live[:i])+.005]
    lift = [live[i]-max(live[i-1], mean[f"lag{i}"][0], mean[f"ext{i}"][0])
            for i in (3, 5, 6)]
    star = {k: d["star"][0] for k, d in data["pooled"].items()}
    flags = dict(records=live[6] == max(live) and len(records) >= 3 and records[-1] >= 5,
                 swaps=min(lift) >= .005,
                 rates=all(np.all(mean["g6"]-mean[k] >= [.02, .01, 0]) for k in controls),
                 depth=all(star["g6"] > star[k] for k in controls),
                 extra=np.all(mean["g6"] >= mean["extra"]),
                 safe=all(d["false_accepts"] == 0 for d in data["pooled"].values()))
    assert data["gate"].keys() == flags.keys() | {"lift"}
    assert all(data["gate"][k] == v for k, v in flags.items())
    np.testing.assert_allclose(data["gate"]["lift"], lift, atol=1.e-14)
    return records


def check(data):
    assert data["keys"] == [9376, 9377, 9378]
    assert {"SHUTTLE_RULER.md", "shuttle_ruler.py", "shuttle_ruler_trial.py",
            "shuttle_forks.cpp", "shuttle_forks.py"} <= data["sources"].keys()
    for name, digest in data["sources"].items():
        assert name == Path(name).name and sha256((HERE/name).read_bytes()).hexdigest() == digest
    assert data["blocks"] == len(data["masks"]) == len(data["resets"]) == 8
    assert data["per_block"] == 6 and len(data["panels"]) == 8
    for i, record in enumerate(data["resets"]+[r["school"] for r in data["visits"]]):
        assert record["count"] == (48 if i < 8 else 40)
        assert record["repeats"] == 1 and record["questions"] > 0
        pairs = np.array(record["pairs"]).reshape(2, 3)
        assert pairs.sum(0).tolist() == record["right"]
        assert pairs.sum(1).tolist() == record["left"]
        assert record["verified"] == record["right"][2]+record["left"][1]
        assert pairs.sum() == record["questions"] and record["work"][0] <= record["paid"]

    for i, panel in enumerate(data["panels"]):
        assert panel["side"] == 136+4*i
        for block in data["masks"]:
            arms = block[i]["arms"]
            assert arms.keys() == data["pooled"].keys()
            assert all(len(r["masks"]) == 6 for r in arms.values())
            assert all(a & b == a for a, b in zip(arms["skip"]["masks"],
                                                    arms["extra"]["masks"], strict=True))

    scores = {}
    for name, summary in data["pooled"].items():
        result = []
        total = np.zeros(7, int)
        for i, panel in enumerate(data["panels"]):
            blocks = [b[i]["arms"][name] for b in data["masks"]]
            masks = [a for r in blocks for a in r["masks"]]
            assert len(masks) == 48 and all(0 <= m < 2**16 for m in masks)
            assert masks == panel["arms"][name]["masks"]
            repeats = 4 if name == "extra" else 1
            for block in blocks:
                hits = sum(m.bit_count() for m in block["masks"])
                assert hits <= block["work"][0] <= hits*repeats
                budget(block["work"], 6*16*repeats, panel["side"])
            work = np.sum([r["work"] for r in blocks], 0)
            assert work.tolist() == panel["arms"][name]["work"]
            total += work
            y = rates(masks).reshape(8, 6, 3).mean(1)
            np.testing.assert_allclose(y.mean(0), panel["arms"][name]["rates"], atol=1.e-14)
            result.append(y)
        assert summary["work"] == total.tolist() and summary["false_accepts"] == 0
        scores[name] = np.mean(result, 0)
        np.testing.assert_allclose(scores[name].mean(0), summary["rates"], atol=1.e-14)
        valid = np.mean(result, 1) >= .5
        assert summary["star"] == (valid*np.arange(136, 165, 4)[:, None]).max(0).tolist()
    gate(data, scores)
    return grades(data), scores


def audit():
    if not __debug__:
        raise RuntimeError("enable assertions")
    data = json.loads((HERE/"shuttle-ruler-9378.json").read_text())
    pairs, scores = check(data)
    print("G6 minus control in points. Paired SE over recipient blocks.")
    for name, s in scores.items():
        d = 100*(scores["g6"]-s)
        print(name, np.round(100*s.mean(0), 2), data["pooled"][name]["star"],
              np.round(d.mean(0), 2), np.round(d.std(0, ddof=1)/np.sqrt(len(d)), 2))
    a, b = pairs.transpose(2, 0, 1)
    print("strict reversals, win ties", (a*b < 0).sum(1), (b == 0).sum(1))
    print("preferred score gain", np.round(abs(a).mean(1), 5))
    print("verified preferred gain", np.round(100*(np.sign(a)*b).mean(1), 3))
    print("available gain", np.round(100*abs(b).mean(1), 3))
    print("successes", sum(v["work"][0] for v in data["pooled"].values()))
    print("new records", gate(data, scores), data["gate"])


if __name__ == "__main__":
    audit()
