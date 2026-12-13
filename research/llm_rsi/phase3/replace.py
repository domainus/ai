"""After the run, substitute a controller or a training set at the same decision."""

import json

import numpy as np

from . import abstraction as a, programs as p


def choices(record):
    key = record["seed"]
    public = p.Exercises(key, "practice", record["data"]["practice"])
    new = p.Exercises(key, "application", record["data"]["application"])
    score = np.asarray(record["outputs"]["higher"])

    def payoff(rule):
        return int(score[np.arange(len(score)), new.deploy(rule)].sum())

    # Give each new student exactly five old menus instead of its five fresh ones.
    past = []
    targets = new.sources[np.arange(len(new.code))[:, None], new.tie]
    for i in range(len(public.code)):
        ids = [j for j in range(i//6*6, i//6*6+6) if j != i]
        f = a.views(public.sources[ids], public.ranks[ids], targets.reshape(-1, 6, 5))
        past.append(f.reshape(a.MASKS, len(new.code), 36))

    def old(rule):
        choices = np.array([a.predict(rule, row).argmax(-1) for row in past])
        return score[np.arange(len(score)), new.tie[np.arange(len(score)), choices]].sum(-1).tolist()

    results = {}
    for sig, arms in record["history"].items():
        path = arms["self"]
        substitutions = []
        for g, (q, actual) in enumerate(zip(p.snapshots(path)[:-1], path, strict=True), 1):
            stats = {}
            first = next((tuple(z["rule"]) for z in path[:g-1] if z["winner"]), a.WHOLE)
            for name, teacher in (("initial", a.WHOLE), ("first", first),
                                  ("self", q)):
                proposals = p.choose((key, g), q, teacher, path[:g-1])
                reward = [public.grade(rule, 6*g, p.JURIES[sig]) for rule in proposals]
                winner = proposals[reward.index(max(reward))]
                if name == "self":
                    assert list(winner) == actual["rule"] and reward == actual["reward"]
                stats[name] = dict(reward=max(reward), fresh=payoff(winner),
                                   changed=list(winner) != actual["rule"])
            substitutions.append(stats)
        results[sig] = dict(swaps=substitutions, fresh=[payoff(q) for q in p.snapshots(path)],
                            old=[old(q) for q in p.snapshots(path)])
    return results


if __name__ == "__main__":
    d = json.loads((p.e.HERE/"relearn-5901.json").read_bytes())
    for name, group in choices(d).items():
        print(name, group["fresh"], np.mean(group["old"], axis=1).round(2))
        print(group["swaps"])
