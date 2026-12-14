"""One public run. Independently replay every program before scoring it."""

from hashlib import sha256
from math import comb
from time import perf_counter
import json

import numpy as np

from . import wrap as w, wrap_train as tr, wrap_teach as t, wrap_bank as bank
from .domain import HERE, seed

KEY = 9334
FILE = HERE/f"wrap-{KEY}.json"
WIDTHS = (19, 21)
JOBS, TRIES = 64, 16
LADDER = np.arange(6, 13)
STATIC = (*tr.FIXED, "g0", "keep", "duo", "diag", "flat", "separate", "relation",
          "guard", "short", "sparse", "preview")
ATTEMPTS = (1, 4, 16)


def decks(n, key, jobs=JOBS):
    pools = w.series(n, [key, "stock"], jobs, w.MAX, 96)
    rng = np.random.default_rng(seed("wrap-attempts", key, n))
    # Each retry samples its own 48 offers in order without replacement.
    iid = rng.permuted(np.broadcast_to(np.arange(96), (jobs, TRIES, w.MAX, 96)), axis=-1)
    batch = pools[np.arange(jobs)[:, None, None, None], np.arange(w.MAX)[:, None],
                  iid[..., :48]]
    return np.ascontiguousarray(batch.reshape(jobs*TRIES, w.MAX, 48, 8))


def values(length):
    hits = (length.reshape(-1, TRIES, 1) >= LADDER).sum(1)
    return np.stack([np.array([1.-comb(TRIES-j, k)/comb(TRIES, k)
                               for j in range(TRIES+1)])[hits] for k in ATTEMPTS], axis=1)


def describe(length):
    grid = values(length).mean(0)
    return dict(depth=float(length.mean()), rates=grid.mean(1).tolist(), grid=grid.tolist(),
                star=[int(max(LADDER[v >= .5], default=0)) for v in grid])


def assess(series, rule, preview=0, fixed=None):
    rows = []
    time, audit = 0., 0.
    for n, deck in series:
        start = perf_counter()
        result = w.play(n, deck, rule, None if fixed is None else fixed[n],
                        sample=preview, key=[KEY, "look", n])
        time += perf_counter()-start
        start = perf_counter()
        sizes = result.length
        for i, k in enumerate(sizes):
            choices = deck[i, np.arange(k), result.pick[i, :k]]
            if not w.replay(n, choices):
                raise ArithmeticError("incorrect commutator")
        audit += perf_counter()-start
        rows.append(dict(n=n, pick=tr.digest(result.pick), length=sizes.tolist(),
                         work=tr.report(result.work), **describe(sizes)))
    lengths = np.hstack([r["length"] for r in rows])
    return dict(seconds=time, replay=audit, invalid=0, by_width=rows, **describe(lengths))


def contest(series, rules, fixed=None):
    seen, out = {}, {}
    for name, rule in rules.items():
        preview = 32 if name == "preview" else 0
        code = (tr.digest(rule), preview)
        if code in seen:
            # Report logical rates/work but only one execution per identical search.
            out[name] = dict(out[seen[code]], shared_with=seen[code])
        else:
            out[name] = assess(series, rule, preview, fixed)
            seen[code] = name
        print(name, round(out[name]["depth"], 3),
              np.round(out[name]["rates"], 4), out[name]["star"], flush=True)
    return out


def paired(a, b):
    def each(row):
        lengths = np.hstack([z["length"] for z in row["by_width"]])
        return values(lengths).mean(-1)
    gap = each(a)-each(b)
    return dict(delta=gap.mean(0).tolist(), se=(gap.std(0, ddof=1)/len(gap)**.5).tolist())


def screen(rows):
    target = rows["g6"]
    compare = {k: paired(target, rows[k]) for k in (*STATIC, "g1", "g2", "g3", "g4", "g5")}
    incumbent = np.max([rows[k]["rates"] for k in STATIC], axis=0)
    records = np.maximum.accumulate([rows[k]["rates"][0] for k in tr.STEPS])
    gains = np.diff(records)
    checks = dict(records=bool(sum(gains >= .005) >= 3 and max(gains[-2:]) >= .005),
                  win=bool(np.all(target["rates"]-incumbent >= [.02, .01, 0])),
                  frontier=target["star"][0] > max(rows[k]["star"][0] for k in STATIC),
                  teacher=compare["g1"]["delta"][0] >= .01)
    return dict(checks=checks, passed=all(checks.values()), compare=compare)


def main():
    if FILE.exists():
        raise FileExistsError(FILE)
    clock = perf_counter()
    w.native()
    path, logs = tr.chain()
    sources = {**path, **{k: v for k, v in t.HAND.items() if k != "size"}}
    pupils, reset = tr.replace(sources)
    series = [(n, decks(n, KEY)) for n in WIDTHS]
    # Shadow planning is extra search at deployment only, never a source teacher.
    direct = contest(series, dict(sources, preview=t.G0*.01))
    student = contest(series, dict(pupils, preview=t.G0*.01))
    common = {}
    for n, deck in series:
        fixed = np.full(deck.shape[:2], -1, np.int32)
        fixed[:, 0] = w.play(n, deck[:, :1].copy(), t.HAND["duo"]).pick[:, 0]
        common[n] = fixed
    swap = contest(series, {k: sources[k] for k in ("g0", "g1", "g6", *tr.FIXED, "duo")}, common)
    gates = dict(builder=screen(direct), pupil=screen(student))
    causal = paired(swap["g6"], swap["g1"])
    gate = all(z["passed"] for z in gates.values()) and causal["delta"][0] >= .005
    files = ("domain.py", "and_word.py", "wrap.cpp", "wrap.py", "wrap_teach.py",
             "wrap_train.py", "wrap_trial.py", "wrap_bank.py", bank.FILE.name, "WRAP.md")
    data = dict(source=tr.TRAIN, reset=tr.RESET, key=KEY,
                hashes={f: sha256((HERE/f).read_bytes()).hexdigest() for f in files},
                logs=logs, fresh=reset, rules={k: v.tolist() for k, v in sources.items()},
                students={k: v.tolist() for k, v in pupils.items()}, direct=direct,
                student=student, fixed=swap, gates=gates, causal=causal, passed=gate,
                seconds=perf_counter()-clock)
    payload = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    with FILE.open("x") as f:
        print(payload, file=f)
    print({k: v["checks"] for k, v in gates.items()}, causal, gate, data["seconds"])


if __name__ == "__main__":
    main()
