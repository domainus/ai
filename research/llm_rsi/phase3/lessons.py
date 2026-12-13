"""Change the learning rule, erase fitted state, then measure one-shot learners."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np

from . import experience as e, questions as q
from .probe import design
from .recount_experience import decode

STUDENTS = 3


def material(key, role, g, i):
    return e.seed("lessons", key, role, g, i)


def menus(key, role, g, block):
    origin = material(key, role, g, -1)
    base = e.parents(decode(block["parent"]), origin)
    return [e.choices(p, decode(log), material(key, role, g, i), (), ())[0]
            for i, (p, log) in enumerate(zip(base, block["donors"], strict=True))]


def collect(bench, writer, key, role, g):
    _, trace = writer.write(material(key, role, g, -1), "parent")
    block = dict(parent=trace, donors=[writer.write(material(key, role, g, i), "donor")[1]
                                     for i in range(e.N)])
    codes = menus(key, role, g, block)
    if role == "query":
        return block
    block.update(credit=[], hits=[])
    for i, slate in enumerate(codes):
        graphs = e.panel(material(key, role, g, i), role, 6)
        table = bench.run(slate, graphs, 1, role)
        residual = np.stack([table[p][:, 0] for p in slate])
        hits = (residual == 0).sum(1)
        block["hits"].append(hits.tolist())
        block["credit"].append((10*hits-np.minimum(residual, 6).sum(1)).tolist())
    return block


def encode(key, role, blocks, raw=False):
    def matrix(menu):
        if raw:
            return design(menu).astype(np.int64)
        return [q.coefficients(p) for p in menu]

    return np.array([[matrix(menu) for menu in menus(key, role, g, block)]
                     for g, block in enumerate(blocks)])


def evolve(key, blocks, histories):
    codes = encode(key, "practice", blocks)
    targets = np.array([row["credit"] for row in blocks])
    hits = np.array([row["hits"] for row in blocks])
    for role, history in histories.items():
        current = history[-1]["recipe"] if history else q.initial(key)
        history.append(q.contest(key, current, role == "edit", codes, targets, hits))


def assign(key, history, support, query):
    recipes = [q.initial(key)]+[h["recipe"] for h in history["edit"]]+[history["scratch"][-1]["recipe"]]
    names = [f"Q{j}" for j in range(len(recipes)-1)]+["scratch"]
    x = q.features(recipes, encode(key, "support", support))
    future = q.features(recipes, encode(key, "query", query))
    y = [row["credit"] for row in support]
    w = q.lessons(x, y).sum(axis=2)
    picks = dict(zip(names, q.predict(w, future).tolist(), strict=True))
    picks["reverse"] = q.predict(-w[-2:-1], future[-2:-1])[0].tolist()
    picks["zero"] = q.predict(0*w[-2:-1], future[-2:-1])[0].tolist()
    raw = encode(key, "support", support, True)[None]
    words = q.lessons(raw, y).sum(axis=2)
    picks["vocabulary"] = q.predict(words, encode(key, "query", query, True)[None])[0].tolist()
    return dict(choices=picks, weights=w.tolist())


def measure_all(bench, key, query):
    hits = []
    for g, block in enumerate(query):
        panels = []
        for i, codes in enumerate(menus(key, "query", g, block)):
            panel = e.panel(material(key, "monitor", g, i), "monitor", 6)
            table = bench.run(codes, panel, e.ATTEMPTS, "monitor")
            panels.append([(table[c] == 0).sum(1).tolist() for c in codes])
        hits.append(panels)
    return hits


def report(history, selection, hits):
    scores = {}
    realized = np.array(hits)
    for name, indexes in selection["choices"].items():
        chosen = np.asarray(indexes)
        vectors = np.take_along_axis(realized[None], chosen[..., None, None], axis=3)
        scores[name] = dict(passes=e.measure(vectors, e.SIZES),
                            hits=vectors.sum(axis=(1, 2, 3, 4)).tolist(), gap=0)
    changed = [i for i, row in enumerate(history["edit"], 1) if row["choice"]]
    first = f"Q{changed[0]}" if changed else "Q0"
    last = f"Q{e.STEPS}"

    def point(name, k="1"):
        return scores[name]["passes"][k]["mean"]

    curve = [point(f"Q{g}") for g in range(e.STEPS+1)]
    checks = dict(revised=len(changed) >= 2, steps=sum(a < b for a, b in zip(curve, curve[1:])) >= 3,
                  retained=point(last, "16") >= point("Q0", "16"),
                  supports=sum(a > b for a, b in zip(scores[last]["hits"], scores[first]["hits"])) >= 2)
    for baseline in ("scratch", "zero", "reverse"):
        checks[baseline] = point(last) > point(baseline)
    for k in ("1", "4"):
        for label, name in (("start", "Q0"), ("first", first), ("vocabulary", "vocabulary")):
            checks[label+k] = point(last, k)-point(name, k) >= .02
    ceiling = int(realized.sum(3).max(2).sum())
    return dict(scores=scores, changed=changed, ceiling_one_support=ceiling,
                checks=checks, passed=all(checks.values()))


def run(key, out):
    if out.exists():
        raise FileExistsError(out)
    clock = perf_counter()
    info = e.start({"LESSONS.md"})
    author, engine = e.Author(), e.Builder()
    practice, history = [], {"edit": [], "scratch": []}
    with ThreadPoolExecutor(6) as pool:
        bench = e.Bench(engine, pool)
        for g in range(e.STEPS):
            practice.append(collect(bench, author, key, "practice", g))
            evolve(key, practice, history)
            print("practice", g+1, [(h[-1]["hits"][0], max(h[-1]["hits"]))
                                   for h in history.values()], round(perf_counter()-clock, 1))
        lock = e.digest([practice, history])
        print("fixed", lock)
        support = [collect(bench, author, key, "support", g) for g in range(STUDENTS)]
        query = [collect(bench, author, key, "query", g) for g in range(STUDENTS)]
        selection = assign(key, history, support, query)
        sealed = e.digest([support, query, selection])
        print("chosen", sealed, round(perf_counter()-clock, 1))
        hits = measure_all(bench, key, query)
    metrics = report(history, selection, hits)
    result = dict(seed=key, **info, runtime=author.setup, practice=practice, history=history,
                  history_sha256=lock, support=support, query=query, selection=selection,
                  choice_sha256=sealed, hits=hits, result=metrics, cost=bench.cost,
                  discovery=e.tokens(e.STEPS*(e.N+1), 0), reset=e.tokens(STUDENTS*2*(e.N+1), 0),
                  seconds=perf_counter()-clock)
    with out.open("x") as f:
        json.dump(result, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    for name, row in metrics["scores"].items():
        print(name, row["hits"], [round(row["passes"][k]["mean"], 4) for k in ("1","4","16")],
              row["passes"]["1"]["d"])
    print(metrics["checks"], round(result["seconds"], 1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, default=5601)
    k = cli.parse_args().seed
    run(k, e.HERE/f"lessons-{k}.json")
