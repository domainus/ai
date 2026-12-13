"""A public Qwen patch stream and paired deployments with only feedback varying."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np

from . import experience as e, modules as m, rubric as r
from .recount_experience import decode


def draw(writer, key, role, i):
    return writer.write(e.seed("transfer", key, role, i), "donor")[1]


def panel(key, role, i):
    return e.panel(e.seed("rubric", key, role, i), role, 1 if role.endswith("-scout") else 6)


def evaluate(bench, menu, graphs, role):
    solvers = list(zip(*map(m.plug, menu), strict=True))
    repeats = e.ATTEMPTS if role == "monitor" else 1
    raw = bench.run([x for row in solvers for x in row], graphs, repeats, role)
    a = np.array([[raw[p] for p in row] for row in solvers])
    if not ((a[0, 7:] == a[0, :1]).all() and (a[1, 1:7] == a[1, :1]).all()):
        raise ValueError("inactive patch changed the score")
    return (a == 0).sum(-1) if role == "monitor" else a[..., 0]


def group(bench, author, key, is_training):
    role = "practice" if is_training else "reset"
    offers, table = [], []
    for i in range((e.STEPS if is_training else 3)*e.N):
        trace = draw(author, key, role, i)
        graphs = panel(key, role, i) if is_training else []
        offers.append(trace)
        scouts = panel(key, role+"-scout", i)
        table.append(evaluate(bench, m.patches(decode(trace)), scouts+graphs, role))
        if (i+1) % e.N == 0:
            print(role, i+1)
    return dict(offers=offers, evidence=np.array(table).tolist())


def unpack(group, training):
    menus = [m.patches(decode(log)) for log in group["offers"]]
    a = np.array(group["evidence"])
    if training:
        return menus, a.reshape(e.STEPS, e.N, 2, 13, 42)
    return menus, a.reshape(3*e.N, 2, 13, 6)


def report(paths, choices, outcomes):
    hits = np.asarray(outcomes)
    maximum, shared = m.upper(hits.sum(-1))
    total = int(hits.shape[0]*2*hits.shape[-1]*e.ATTEMPTS)
    summary = {}
    for name, picked in choices.items():
        indexes = np.asarray(picked)
        own, other = [np.take_along_axis(hits, a[..., None, None], axis=2) for a in
                      (indexes, indexes[:, ::-1])]
        summary[name] = dict(passes=e.measure(own, e.SIZES), gap=0, hits=int(own.sum()),
                             by_stage=own.sum((0, 2, 3)).tolist(), swapped=int(other.sum()))
    changed = [i for i, record in enumerate(paths["edit"], 1) if record["pick"]]
    first = "G"+str(changed[0] if changed else 0)
    last = f"G{e.STEPS}"
    end, start = summary[last], summary[first]
    curve = [summary[f"G{i}"]["hits"] for i in range(e.STEPS+1)]

    def rate(name, k):
        return summary[name]["passes"][k]["mean"]

    checks = dict(adoptions=len(changed) >= 2, steps=sum(a < b for a, b in zip(curve, curve[1:])) >= 3,
                  response=end["hits"] > end["swapped"],
                  interaction=end["hits"]-end["swapped"] > start["hits"]-start["swapped"],
                  both=all(x > y for x, y in zip(end["by_stage"], start["by_stage"], strict=True)),
                  common=end["hits"] > int(shared.sum()), retain=rate(last, "16") >= rate("G0", "16"))
    for control in ("scratch", "stage"):
        checks[control] = end["hits"] > summary[control]["hits"]
    for label, arm in (("first", first), ("simple", "G0"), ("fixed", "fixed")):
        for k in ("1", "4"):
            checks[label+k] = rate(last, k)-rate(arm, k) >= .02
    return dict(starts=total, common=int(shared.sum()), separate=int(maximum.sum()), changed=changed,
                scores=summary, checks=checks, passed=all(checks.values()))


def recount(record):
    train, raw = unpack(record["practice"], True)
    test, scouts = unpack(record["reset"], False)
    paths = r.evolve(record["seed"], raw)
    assert paths == record["paths"]
    assert e.digest([record["practice"], paths]) == record["path_digest"]
    choices = r.choose(paths, train, raw, test, scouts)
    assert choices == record["choices"]
    assert e.digest([record["reset"], choices]) == record["choice_digest"]
    result = report(paths, choices, record["hits"])
    assert result == record["result"]
    return result


def run(key):
    dest = e.HERE/f"transfer-{key}.json"
    if dest.exists():
        raise FileExistsError(dest)
    start = perf_counter()
    info, writer = e.start({"TRANSFER.md", "MODULES.md"}), e.Author()
    with ThreadPoolExecutor(6) as pool:
        bench = e.Bench(e.Builder(), pool)
        practice = group(bench, writer, key, True)
        train, raw = unpack(practice, True)
        paths = r.evolve(key, raw)
        lock = e.digest([practice, paths])
        print("fixed", lock, round(perf_counter()-start, 1))
        reset = group(bench, writer, key, False)
        test, scouts = unpack(reset, False)
        choices = r.choose(paths, train, raw, test, scouts)
        fixed = e.digest([reset, choices])
        print("selected", fixed, round(perf_counter()-start, 1))
        hits = []
        for i, menu in enumerate(test):
            hits.append(evaluate(bench, menu, panel(key, "monitor", i), "monitor").tolist())
            if (i+1) % e.N == 0:
                print("panels", i+1, round(perf_counter()-start, 1))
    data = dict(seed=key, **info, runtime=writer.setup, costs=bench.cost,
                tokens=e.tokens(len(train)+len(test), 0), practice=practice, paths=paths,
                path_digest=lock, reset=reset, choices=choices, choice_digest=fixed, hits=hits,
                result=report(paths, choices, hits), seconds=perf_counter()-start)
    with dest.open("x") as f:
        print(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    print(data["result"]["checks"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, default=5701)
    run(cli.parse_args().seed)
