"""Use paid static trials as a public table for alternative question policies."""

from hashlib import sha256
import json
from random import Random

import numpy as np

from .domain import HERE, FEATURES, GATES, seed
from .editor import COLOR, ORDER
from .induce import choices, predicates
from .patches import parents, unpack
from .pilot import digest
from .value import forecast

POLICIES = ("decision", "variance", "greedy", "random", "passive")
NAMES = sorted({stage+"."+f+sign for stage, fs in
                (("order", ORDER), ("color", COLOR), ("repair", FEATURES))
                for f in fs for sign in ("", "+", "-")}
               | {"gate."+g+s for g in GATES for s in "+-"}
               | {"repair."+f+g+s for f in FEATURES for g in GATES for s in "+-"})


def design(slate):
    return np.array([[predicates(code)[name] for name in NAMES] for code in slate], float)


def splice(parent, prompt, k):
    donors = [unpack(s, True) for s in prompt["raw"]]
    return choices(tuple(parent), donors, k, (), ())[0]


def practice(row):
    key = row["seed"]
    current = row["main"]["base"]
    for g, record in enumerate(row["main"]["history"]["static"], 1):
        offers = []
        for i, prompt in enumerate(row["main"]["draws"][g-1]):
            slate = splice(current[i], prompt, seed("experience", key, g, i))
            offers.append(design(slate))
        yield offers, [r["credit"] for r in record["trials"]]
        current = record["deployed"]


def resets(row):
    tests = []
    for t, b in enumerate(row["reset"]):
        k = seed("experience-reset", row["seed"], t)
        base = parents([unpack(s, True) for s in b["initial"]["raw"]], k)
        for i, record in enumerate(b["records"]):
            slate = splice(base[i], record["trace"], seed(k, i))
            assert list(slate[0]) == record["deployed"]["parent"]
            scores = record["scout"]["uniform"]
            assert list(slate[scores.index(max(scores))]) == record["deployed"]["uniform"]
            tests.append((design(slate), [s[0] for s in scores]))
    return tests


def select(strategy, key, mu, c, menu, future):
    pred = menu @ mu
    rng = Random(key)
    a = int(pred.argmax())
    rest = [j for j in range(len(pred)) if j != a]
    if strategy == "passive":
        return rng.sample(range(len(pred)), 2)
    if strategy == "random":
        return [a, rng.choice(rest)]
    d = menu[rest]-menu[a]
    if strategy == "decision":
        values = forecast(mu, c, d, future)
    elif strategy == "variance":
        updates = d @ c
        values = (updates**2).sum(1)/(1+(d*updates).sum(1))
    elif strategy == "greedy":
        values = pred[rest]
    else:
        raise ValueError(strategy)
    return [a, rest[int(values.argmax())]]


def update(m, c, d, y):
    v = c @ d
    t = 1+d @ v
    return m+v*((y-d @ m)/t), c-np.outer(v, v)/t


def learn(policy, key, episodes):
    m = np.zeros(len(NAMES))
    c = np.eye(len(NAMES))/3
    states = [m]
    history = []
    for g, (menus, scores) in enumerate(episodes, 1):
        pairs = [select(policy, seed(key, "buy", g, i), m, c, menu, menus[:i]+menus[i+1:])
                 for i, menu in enumerate(menus)]
        observed = []
        for menu, table, (a, b) in zip(menus, scores, pairs, strict=True):
            y = table[b]-table[a]
            observed.append(y)
            m, c = update(m, c, menu[b]-menu[a], y/72)
        history.append(dict(pairs=pairs, credit=observed))
        states.append(m)
    return states, history


def replay(row):
    models, history = {}, {}
    episodes = list(practice(row))
    for name in POLICIES:
        models[name], history[name] = learn(name, row["seed"], episodes)
    lock = digest(history)
    tests = resets(row)
    results = {}
    for name, states in models.items():
        picks = [[int((menu @ m).argmax()) for menu, _ in tests] for m in states]
        scores = [[table[j] for (_, table), j in zip(tests, seq, strict=True)] for seq in picks]
        results[name] = dict(picks=picks, scores=scores, hits=list(map(sum, scores)))
    end = results["decision"]["hits"]
    checks = dict(steps=sum(x > y for x, y in zip(end[1:], end)) >= 3,
                  first=end[-1]-end[1] >= 9, passive=end[-1] > results["passive"]["hits"][-1])
    for name in ("greedy", "random"):
        checks[name] = end[-1]-results[name]["hits"][-1] >= 9
    return dict(histories=history, lock=lock, results=results, oracle=sum(max(x) for _, x in tests),
                checks=checks, passed=all(checks.values()))


if __name__ == "__main__":
    source = HERE/"experience-5501.json"
    blob = source.read_bytes()
    report = replay(json.loads(blob))
    report["source"] = sha256(blob).hexdigest()
    for a, v in report["results"].items():
        print(a, v["hits"])
    print("best", report["oracle"], report["checks"])
    with (HERE/"probe-5501.json").open("x") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False)
        f.write("\n")
