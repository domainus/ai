"""Post-hoc 54J checks. Regenerate only public lessons and unlabeled graphs."""
from hashlib import sha256
import json

import numpy as np

from . import shuttle_forks as f, shuttle_ruler as r
from . import shuttle_ruler_check as check, shuttle_ruler_trial as trial
from .domain import HERE, seed


def margin_rms(rank, scores):
    """RMS over unordered pairs in the original menus, counting each menu."""
    z = np.repeat(scores, 2, axis=0)
    count = np.bincount(rank)
    total = np.zeros((len(count), z.shape[1]))
    np.add.at(total, rank, z)
    # Sum_{i<j} (z_i-z_j)^2 = n Sum_i (z_i-mean)^2 within a menu.
    n = count[rank, None]
    return np.sqrt((n*(z-total[rank]/n)**2).sum(0)/max(1, (count*(count-1)).sum()//2))


def intervene(lab, rule, stats):
    """Change the response on selected rows only. Keep the ridge design fixed."""
    a, b = stats.T
    score = lab.y[:, :7]@rule
    inverted = (a == 0) & (b == -1) & (score < 0)
    targets = {
        "repair": np.where(inverted, 1., score),
        "proof_first": np.where(b == -1, 1., score),
        "tie_wins": np.where((a == 1) & (b == 1), 0., score),
        "no_forks": score-rule[3]*lab.y[:, 3],
        "no_cycles": score-rule[6]*lab.y[:, 6],
    }
    weights = r.Lab.fit(lab.x, np.column_stack(list(targets.values()))).table
    return dict(zip(targets, weights.T, strict=True))


def diagnostic(data):
    vectors, receipt = r.language()
    if receipt["activations"] != data["qwen"]["activations"]:
        raise ValueError("different Qwen readout")
    names = ["g0", "g1", "g2", "g3", "g4", "g5", "g6", "wins", "fast", "left"]
    rules = [np.array(data["rules"][n]) for n in names[:-2]]
    margins, labels, searches, results = [], [], [], []
    for i, reset in enumerate(data["resets"]):
        key = seed("ruler-reset", 9377, i)
        lessons, record = f.schoolbook(key, 8, 108, 48)
        if record["digest"] != reset["digest"]:
            raise ValueError("different paired branch record")
        lab = r.Lab.build(lessons, vectors)
        weights = [lab.pupil(u) for u in rules]+[lab.table[:, 2], lab.reference]
        for name, weight in zip(names, weights, strict=True):
            if trial.vector(weight) != reset["learner"][name]:
                raise ValueError("different pupil")
        stats = np.concatenate([entry[3][:, :, 0] for entry in lessons])
        changes = intervene(lab, rules[6], stats)
        searches.append(stats)
        labels.append(np.column_stack([lab.y[:, :7]@u for u in rules]+
                                      [lab.y[:, 2], lab.y[:, -1]]))
        for h in trial.LADDER:
            grid, jobs, _ = f.tasks(seed("ruler-held", 9378, i), 9, h, trial.PER)
            logits = {k: [] for k in [*changes, "g6_at_g0_margin"]}
            for job in jobs:
                x = r.features(job.graph, vectors)
                scores = x@np.stack(weights, axis=1)
                z = np.stack([r.scale(s) for s in scores.T], axis=1)
                spread = margin_rms(job.agent.rank, z)
                margins.append(spread)
                for name, w in changes.items():
                    logits[name].append(r.scale(x@w))
                logits["g6_at_g0_margin"].append(z[:, 6]*spread[0]/spread[6])
            tapes = np.stack([j.keys[None] for j in jobs])
            results.append({k: trial.grade(grid, jobs, v, tapes) for k, v in logits.items()})
    a, b = np.concatenate(searches).T
    y = np.concatenate(labels)
    result = {"names": names, "board_mean_margin_rms": np.mean(margins, 0).tolist()}
    for label, mask in (("win_proof", (a == 1) & (b == -1)),
                        ("timeout_proof", (a == 0) & (b == -1)),
                        ("win_timeout", (a == 1) & (b == 0)),
                        ("timeout_win", (a == 0) & (b == 1)),
                        ("win_win", (a == 1) & (b == 1)),
                        ("timeout_timeout", (a == 0) & (b == 0))):
        result[label] = dict(total=int(mask.sum()), prefer_rival=(y[mask] < 0).sum(0).tolist(),
                             tie=(y[mask] == 0).sum(0).tolist())
    omit_time = [{k: {n: row[n] for n in ("masks", "digest", "work")}
                  for k, row in block.items()} for block in results]
    return dict(**result, trials=omit_time)


def summarize(data, results):
    _, scores = check.check(data)
    for name in results[0]:
        arms = [panel[name] for panel in results]
        for i, arm in enumerate(arms):
            assert arm["work"][0] == sum(m.bit_count() for m in arm["masks"])
            check.budget(arm["work"], 96, 136+4*(i % 8))
        rates = check.rates([m for arm in arms for m in arm["masks"]]).reshape(8, 48, 3).mean(1)
        diff = 100*(rates-scores["g6"])
        print(name, np.round(100*rates.mean(0), 3), np.round(diff.mean(0), 3),
              np.round(diff.std(0, ddof=1)/np.sqrt(8), 3))


if __name__ == "__main__":
    source = (HERE/"shuttle-ruler-9378.json").read_bytes()
    data = json.loads(source)
    out = HERE/"shuttle-ruler-diagnostic-9378.json"
    if not out.exists():
        result = diagnostic(data)
        result["parent"] = sha256(source).hexdigest()
        with out.open("x") as fp:
            print(json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")), file=fp)
    result = json.loads(out.read_bytes())
    assert result["parent"] == sha256(source).hexdigest()
    summarize(data, result.pop("trials"))
    print(result)
