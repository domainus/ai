"""Can a failed calibration search teach a worker preference for new tasks?"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from . import blocker, catalogue, crew, market
from .domain import HERE, seed
from .market_trial import save
from .pilot import digest

KEY = 7402
CAL = ((10, 4, 8), (18, 4, 12))
PANEL = ((32, 5, 14), (36, 5, 16))
METHODS = {"fixed":(), "hits":("hit",), "matrix":("input",), "trail":("trace",),
           "proof":("cuts",), "witness":("yes",), "all":("input", "trace", "cuts", "yes")}


def recurrence(x):
    a = x.astype(float)
    c = a.T@a
    counts = c[np.triu_indices(len(c), 1)]
    return np.r_[(counts[:, None] == np.arange(6)).mean(0), counts.std(), counts.max()]


def lesson(key, params, spec):
    a, _ = catalogue.supply(key, *params, *spec)
    b = params[0]
    w, work, log = crew.attempt(a, [seed(key, "start")], 4, b, record=True)
    hit = int(work[0, 0])
    f = catalogue.features(a)
    stats = dict(input=recurrence(a), hit=np.array([hit]), trace=np.zeros(18),
                 yes=np.zeros(17), cuts=np.zeros(20))
    cases = {}
    if hit:
        stats["yes"] = f[w[0]].mean(0)
    else:
        stats["trace"] = np.r_[f[log[:, 1]].mean(0), log[:, 0].max()]
        for _, j, cut in blocker.unpack(a, log):
            cases[cut] = j
        if cases:
            widths = np.array(list(map(len, cases)))
            avg = np.mean([f[list(i)].mean(0) for i in cases], 0)
            stats["cuts"] = np.r_[avg, len(cases), widths.mean(), widths.min()]
    return stats, [len(c) for c in cases], work[0]


def calibrate(arg):
    key, params, spec = arg
    trials = [lesson(seed(key, *params, j), params, spec) for j in range(4)]
    data, widths, work = zip(*trials, strict=True)
    signals = {k:np.mean([d[k] for d in data], 0) for k in data[0]}
    return signals, sum(map(bool, widths)), Counter(w for c in widths for w in c), sum(work)


def responses(arg):
    key, panel, n, spec = arg
    total = np.zeros((2, 4), int)
    pairs = []
    for params in panel:
        t = seed(key, *params)
        a, _ = catalogue.supply(t, *params, *spec)
        co = 1.5*catalogue.features(a)[:, 6]
        starts = [seed(t, j) for j in range(n)]
        both = np.stack([crew.attempt(a, starts, 4, params[0], f)[1].sum(0) for f in (co, -co)])
        total += both
        pairs.append(both[:,0].tolist())
    return np.array(pairs), total


def regress(tx, ty, x):
    mu, sd = tx.mean(0), np.maximum(tx.std(0), 1e-6)
    q = (tx-mu)/sd
    w = np.linalg.solve(q.T@q+np.eye(len(mu))*.1*len(q), q.T@(ty-ty.mean()))
    return (x-mu)/sd@w+ty.mean()


def freeze(train, end, responses):
    diff = responses[:, 0]-responses[:, 1]
    choices = {}
    for name, fields in METHODS.items():
        if not fields:
            choices[name] = np.full(len(end), int(diff.mean()<0))
            continue
        def features(rows):
            return np.stack([np.concatenate([r[0][f] for f in fields]) for r in rows])
        score = regress(features(train), diff, features(end))
        choices[name] = (score < 0).astype(int)
        if name in ("proof", "all"):
            choices[name+"_rotate"] = np.roll(choices[name], 1)
    choices["sign"] = np.array([int(r[0]["yes"][6]<0) for r in end])
    return {name: x.tolist() for name, x in choices.items()}


def summary(records, choices, values):
    n = len(records)
    work = sum(r[3] for r in records)
    widths = sum((r[2] for r in records), Counter())
    solved = [int(r[3][0]) for r in records]
    covered = sum(r[1] for r in records)
    scores = {}
    for label, mask in (("all",np.ones(n,bool)), ("none",np.array(solved)==0)):
        totals = {k:int(values[np.arange(n), v][mask].sum()) for k, v in choices.items()}
        scores[label] = dict(markets=int(mask.sum()), denominator=int(mask.sum())*8,
                             totals=totals, co=int(values[mask,0].sum()), anti=int(values[mask,1].sum()),
                             retrospect=int(values[mask].max(1).sum()))
    return dict(work=work.tolist(), widths=widths, solved=solved, certified=covered, scores=scores)


def screen(pool):
    start = perf_counter()
    markets = [(seed(KEY,i),s) for i,s in enumerate(market.specs(seed(KEY,"spec"),960))]
    p = list(pool.map(responses, [(k,[(24,5,12)],2,s) for k,s in markets[:640]]))
    practice = np.array([r[0][0] for r in p])
    record, tests = {}, {}
    for params in CAL:
        cal = list(pool.map(calibrate, [(k,params,s) for k,s in markets]))
        choices = freeze(cal[:640], cal[640:], practice)
        tests[params[0]] = cal[640:]
        record[params[0]] = dict(choices=choices, training_cost=sum(r[3] for r in cal[:640]).tolist())
    lock = digest(record)
    print("Frozen", lock, perf_counter()-start)
    q = list(pool.map(responses, [(k,PANEL,4,s) for k,s in markets[640:]]))
    outcomes = np.stack([r[0] for r in q])
    totals = {b:summary(cal, record[b]["choices"], outcomes.sum(1)) for b,cal in tests.items()}
    return dict(key=KEY, frozen=record, lock=lock, training=practice.tolist(), outcomes=outcomes.tolist(),
                results=totals, paired_cost=[sum(r[1] for r in rows).tolist() for rows in (p,q)],
                seconds=perf_counter()-start)


if __name__ == "__main__":
    path = HERE/f"blocks-{KEY}.json"
    if path.exists():
        raise FileExistsError(path)
    crew.kernel()
    with ThreadPoolExecutor(5) as executor:
        data = screen(executor)
    save(path, data)
    for b, result in data["results"].items():
        print(b, result["work"], result["widths"], result["certified"], result["scores"])
    print(data["seconds"])
