"""38A. Public assignment and fresh-improver evaluation after all weights are frozen."""

from math import comb
from time import perf_counter

import numpy as np

from . import carry_train as t, lesson_rule, lesson_trial as d
from .scope_trial import HERE, write, enc

r = t.r
RUNGS = (4, 6, 8, 12, 16, 20, 24)
VENDORS, SAMPLES = 192, 16


def code():
    names = ("carry_rule.py", "carry_train.py", "carry_trial.py", "carry_check.py", "CARRY.md")
    return {**d.code(), **{name: enc.digest(HERE/name) for name in names}}


def deployment(vectors):
    for n in RUNGS:
        data, y = r.school(t.DEPLOY, [7], n, VENDORS)
        origin = r.scores(np.eye(vectors.shape[1]), data, vectors)
        rng = np.random.default_rng(r.task.seed("cross-tries", t.DEPLOY, n))
        draws = rng.gumbel(scale=.01, size=(2, VENDORS, 4*SAMPLES, n, n))
        yield data, y, tuple(map(d.norm, origin)), draws


def ladder(vectors, weights, base):
    ids = np.array_split(np.arange(len(base.x)), len(weights))
    per = [r.scores(w, r.School(*(v[i] for v in (base.a, base.b, base.x, base.z))), vectors)
           for i,w in zip(ids, weights, strict=True)]
    return tuple(map(np.concatenate, zip(*per, strict=True)))


def pack(bits):
    return np.packbits(bits, bitorder="little").tobytes().hex()


def outcomes(pair, truth, scales, noise, extra):
    tries = SAMPLES*(4 if extra else 1)
    pred, choice = [], []
    for raw, scale, draw in zip(pair, scales, noise, strict=True):
        score = raw*(scale/d.norm(raw))
        pred.append(r.task.decode(score[:, None] + draw[:, :tries]))
        choice.append(raw.argmax(-1))
    a, b = pred
    ok = (a == np.take_along_axis(b, truth[:, None], axis=-1)).all(-1)
    accept = (a == choice[0][:, None]).all(-1) & (b == choice[1][:, None]).all(-1)
    clean = (r.join(*pair) == truth).all(-1)
    rates = [1 - sum(comb(tries-i, k) for i in ok.sum(-1).tolist())/(len(ok)*comb(tries, k))
             for k in ((4, 16, 64) if extra else (1, 4, 16))]
    return dict(ok=pack(ok), greedy=pack(clean), accept=pack(accept), hit=rates,
                map=float(clean.mean()), gap=float(accept.mean()-ok.mean()),
                false=float((accept & ~ok).mean()))


def summarize(rows):
    stats = {k: np.mean([v[k] for v in rows], axis=0).tolist() for k in ("hit","map","gap","false")}
    depth = max([0]+[n for n,x in zip(RUNGS, rows, strict=True) if x["hit"][0] >= .5])
    return dict(rows=rows, d=depth, **stats)


def compare(rows):
    path = [rows[f"g{i}"] for i in range(7)]
    end = path[-1]
    controls = [rows[name] for name in t.CONTROLS if name in rows]
    diff = np.array(end["hit"]) - np.max([v["hit"] for v in controls], axis=0)
    rises = np.diff([v["hit"] for v in path], axis=0)
    return dict(margin=diff.tolist(), growth=bool(np.all(rises[:, :2] > 0)),
                frontier=end["d"] > max(x["d"] for x in controls),
                win=bool(np.all(diff >= [.02, .01, 0.])),
                gap=bool(max(abs(x["gap"]) for x in path) <= .15))


def screen(direct, reset):
    swaps = [direct[f"g{i}"]["hit"][0] - max(direct[k+str(i)]["hit"][0]
             for k in ("zero","one","back")) for i in t.SWAPS]
    a, b = compare(direct), compare(reset)
    veto = any(not row[k] for row in (a,b) for k in ("growth","frontier","win","gap"))
    causal = min(swaps) >= .005
    extra = all(x > y for x,y in zip(direct["g6"]["hit"], direct["extra"]["hit"], strict=True))
    return dict(direct=a, reset=b, causal=causal, swaps=swaps, extra=extra,
                pass_tier1=causal and extra and not veto)


def run(vectors, eps):
    start = perf_counter()
    logs, heads, trace = t.fit(vectors, eps)
    trained = perf_counter()
    repeats, books = t.reset(vectors, eps, {k:v for k,v in logs.items()
                                if k.startswith("g") or k in t.CONTROLS})
    ready = perf_counter()
    deployment_hash = {k:t.digest(v) for k,v in heads.items()}
    reset_hash = {k:list(map(t.digest, v)) for k,v in repeats.items()}
    direct = {k:[w] for k,w in heads.items()}
    direct["extra"] = [heads["g0"]]
    suites = {"direct": direct, "reset": repeats}
    tests = {name:{key:[] for key in arm} for name,arm in suites.items()}
    for data, truth, scales, draws in deployment(vectors):
        for name, arm in suites.items():
            for key, states in arm.items():
                raw = ladder(vectors, states, data)
                tests[name][key].append(outcomes(raw, truth, scales, draws, key=="extra"))
    a,b = ({k:summarize(rows) for k,rows in block.items()} for block in tests.values())
    return dict(train=trace, heads=deployment_hash, reset_heads=reset_hash, books=books,
                direct=a, reset=b, screen=screen(a,b), seconds=[trained-start,ready-trained,perf_counter()-ready])


def main():
    vectors = lesson_rule.load().x.astype(float)
    for mode, eps in t.MODES.items():
        output = run(vectors, eps)
        print(mode, output["screen"], output["seconds"], flush=True)
        write(HERE/f"carry-{mode}-{t.FIT}.json", dict(mode=mode, code=code(), **output))


if __name__ == "__main__":
    main()
