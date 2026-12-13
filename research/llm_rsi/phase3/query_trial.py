"""16B. Fix all learning histories, then evaluate public schedule witnesses."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from random import Random
from time import perf_counter

import numpy as np

from . import schedule as s, teach_queries as tq
from .domain import HERE, seed
from .inquiry_rule import Histograms, ask_policy, update
from .offspring import start
from .pilot import ATTEMPTS, digest, measure

PLATFORMS = 12
BUDGET = 29


@lru_cache(None)
def engine():
    return Histograms()


def calibrate(program, ask):
    n = s.TYPES
    if program == "bisect":
        rows = []

        def log(i, t):
            rows.append((i, t, ask(i, t)))
            return rows[-1][-1]
        s.bisect(n, BUDGET, log)
    else:
        rows = ask_policy(engine(), n, BUDGET, program, ask)
    masks = ((1 << n)-1,)*n
    for i, t, answer in rows:
        masks = update(masks, i, t, answer)
    counts = engine().counts(masks)
    assert len(rows) == BUDGET
    upper = tuple(int(np.flatnonzero(row)[-1])+1 for row in counts)
    size, decode = s.matching(n, rows)
    assert size == counts[0].sum()
    if size <= 128:
        return rows, upper, size, sorted(decode(i) for i in range(size)).__getitem__
    return rows, upper, size, decode


def certify(blocks, plan, upper, profile, nominal):
    issued = s.check(blocks, plan, upper)
    truth = s.check(blocks, plan, profile)
    if issued and not (nominal and truth):
        raise ArithmeticError("unsound certificate")
    return int(issued), int(truth), int(nominal and not truth), int(truth and not nominal)


def evaluate(tasks, profile, bounds, guesses, key):
    result = []
    for (blocks, prepared), row in zip(tasks, guesses, strict=True):
        flags = []
        for t, guess in enumerate(row):
            length, witness = s.schedule(prepared, guess, seed("dispatch", key, len(blocks), t))
            flags.append(certify(blocks, witness, bounds, profile, length <= s.deadline(len(blocks))))
        result.append(list(map(sum, zip(*flags, strict=True))))
    return result


def platform(args):
    key, i, j, programs = args
    clock = perf_counter()
    label = seed(key, "platform", i, j)
    profile = tuple(Random(seed(label, "runtime")).sample(s.RUNTIME, s.TYPES))
    trials, pending, unique = [], [], []
    for program in programs:
        rows, upper, size, decode = calibrate(program, lambda a, t: s.experiment(profile, a, t))
        rng = Random(seed("decode", label))
        samples = [[decode(rng.randrange(size)) for _ in range(ATTEMPTS)] for _ in s.RUNGS]
        item = (upper, samples)
        if item not in unique:
            unique.append(item)
        trials.append([size, unique.index(item), digest(rows)])
        pending.append((upper, samples, rows))
    lock = digest(pending)
    graphs = [s.graph(seed(label, "graph", b), b) for b in s.RUNGS]
    work = [(g, [s.Ready(d) for d in g]) for g in graphs]
    outcomes = [evaluate(work, profile, bounds, guesses, label) for bounds, guesses in unique]
    return dict(i=i, j=j, trials=trials, outcomes=outcomes, sha256=lock, seconds=perf_counter()-clock)


def deploy(key, schools, histories, pool):
    mapping, tasks = [], []
    for i, school in enumerate(schools):
        arms = tq.paired_school(school, histories)
        programs = list(dict.fromkeys(arms.values()))
        mapping.append(dict(programs=programs, ids={k: programs.index(v) for k, v in arms.items()}))
        tasks.extend((key, i, j, programs) for j in range(PLATFORMS))
    return dict(mapping=mapping, rows=list(pool.map(platform, tasks)))


def counts(data, arm):
    results, sizes = [], []
    for row in data["rows"]:
        k = data["mapping"][row["i"]]["ids"][arm]
        count, code, _ = row["trials"][k]
        sizes.append(count)
        results.append(row["outcomes"][code])
    return np.array(results), np.array(sizes)


def summarize(data, arm):
    cube, size = counts(data, arm)
    issued, hits, fp, fn = cube.sum(axis=(0, 1)).tolist()
    trial = cube.shape[0]*len(s.RUNGS)*ATTEMPTS
    return dict(issued=issued, valid=hits, fp=fp, fn=fn, abstained_valid=hits-issued,
                nominal_gap=(fp-fn)/trial, certified_gap=(issued-hits)/trial,
                known=int((size == 1).sum()), expected_id=float((1/size).mean()),
                passes=measure(cube[:, :, 0], s.RUNGS), raw=measure(cube[:, :, 1], s.RUNGS))


def checks(data, mode, role):
    begin = summarize(data, f"{mode}/{role}/g0")["passes"]
    path = [begin]+[summarize(data, f"{mode}/{role}/self{g}")["passes"] for g in range(1, tq.STEPS+1)]
    last = path[-1]
    growth = sum(y["1"]["mean"] > x["1"]["mean"] for x, y in zip(path, path[1:]))
    results = dict(growth=growth, retention=last["16"]["mean"] >= begin["16"]["mean"])
    for target in ["median", "bisect"]+[f"{mode}/{role}/{a}{tq.STEPS}" for a in tq.ARMS[1:]]:
        control = summarize(data, target)["passes"]
        slopes = [last[k]["mean"]-control[k]["mean"] for k in ("1", "4")]
        results[target.split("/")[-1]] = slopes+[last["1"]["d"]-control["1"]["d"]]
    results["pass"] = (growth >= 3 and results["retention"] and all(
        min(a[:2]) >= .02 and a[2] > 0 for a in results.values() if isinstance(a, list)))
    return results


def run(key, out):
    begin = perf_counter()
    meta = start(["TEACH_QUERIES.md", "SCHEDULING.md"])
    offers = tq.propose(key)
    print("Generated proposal bank", round(perf_counter()-begin, 2))
    histories = {mode: tq.train(key, offers, mode) for mode in tq.REGIMES}
    print("Trained", round(perf_counter()-begin, 2))
    with ProcessPoolExecutor(max_workers=8) as pool:
        schools = list(pool.map(tq.reset, [(key, i, draws, histories) for i, draws in enumerate(offers["new"])]))
        frozen = digest([offers, histories, schools])
        print("Histories fixed", frozen, round(perf_counter()-begin, 2))
        data = deploy(key, schools, histories, pool)
    gates = {f"{mode}/{role}": checks(data, mode, role)
             for mode in tq.REGIMES for role in ("single", "double")}
    print(gates)
    report = dict(**meta, seed=key, steps=tq.STEPS, platforms=PLATFORMS, budget=BUDGET,
                  offers=offers, histories=histories, schools=schools, freeze=frozen,
                  data=data, checks=gates, seconds=perf_counter()-begin)
    with out.open("x") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    dest = HERE/f"query-trial-{tq.KEY}.json"
    if dest.exists():
        raise FileExistsError(dest)
    run(tq.KEY, dest)
