"""After-the-fact upper bounds. No policy in the live trial reads these."""
import json
import numpy as np

from . import curriculum as t, relay


def scores(d):
    """Exact hit counts by rung for all possible demonstration pairs and directions."""
    rows = d["blocks"]
    app = t.application(rows["application"])
    trials = np.array(d["monitor"]).reshape(len(app), t.WIDTH, -1, len(t.e.SIZES)).sum(2)
    scores = []
    for b in relay.School(rows["school"]).blocks:
        # action on every application menu. Zero vector takes its first solver.
        val = np.einsum("ijc,mnc->ijmn", b.d, app)
        s = [trials[np.arange(len(app)), choose(val, -1)].sum(-2)
             for choose in (np.argmax, np.argmin)]
        scores.append(np.stack(s, 2))
    return np.concatenate(scores), trials[:, 0].sum(0), trials


def bounds(d):
    raw, tie, trials = scores(d)
    raw_sum = raw.sum(-1)
    school = d["blocks"]["school"]
    result = {}
    for regime, count in t.LABELS.items():
        lab = t.labels(school, "source", count)
        truth = np.sign(lab[:, t.I]-lab[:, t.J])[:, :, None]
        value = np.where(truth > 0, raw[:, :, 0], np.where(truth < 0, raw[:, :, 1], tie))
        ceiling = dict(signed=int(value.sum(-1).max(1).sum()),
                       rungs=value.max(1).sum(0).tolist(),
                       # Relax to permit explicit ties or either orientation.
                       free=int(np.maximum(raw_sum.max((1, 2)), tie.sum()).sum()))
        loss = {}
        for name, row in d["choices"][regime].items():
            idx = np.arange(len(school)), row["pairs"]
            above = raw_sum[idx].max(1)
            observed = value[idx].sum(1)
            assert observed.sum() == d["checks"][regime]["report"][name]["true"]["hits"]
            loss[name] = (int(above.sum()), (above-observed).tolist())
        result[regime] = (ceiling, loss)
    return result, int(trials.sum(-1).max(1).sum())


if __name__ == "__main__":
    answer, direct = bounds(json.loads((t.e.HERE/"lesson-6101.json").read_bytes()))
    print("Direct upper bound", direct)
    for k, (ceiling, loss) in answer.items():
        print(k, ceiling)
        for name in ("g0", "self6", "static6", "flat6", "source6"):
            print(name, *loss[name])
