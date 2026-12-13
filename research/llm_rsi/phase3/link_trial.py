"""Run a single public match-and-teach screen. Never read a sealed task."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

from . import crew, dialects as a, profile_batch as pb, profile_bp as bp, profile_rule as pr
from . import link_model as lm, link_school as school, link_teacher as lt
from .domain import HERE, seed
from .market_trial import save
from .offspring import start
from .pilot import digest, measure
from .profile_trial import gate

COUNT = 96
DEPTH = tuple(range(1, 7))
EXTRA = 9
WEIGHT = .80


def prove(key, v):
    t, _ = a.example(seed(key, "table"), v, 26, 4, 6)
    y, work = t.search(seed(key, "solve"), bp.log_ratio(t))
    if work[0, 0] and t.rho > 0:
        return t.summary(y[0])/np.sqrt(t.rho*(1+t.rho/3)), work[0]
    return np.zeros_like(v), work[0]


def link(key):
    u = a.rotation(seed(key, "site"), lm.D)
    x, y = [], []
    cost = np.zeros(4, np.int64)
    for i in range(lm.N):
        v = 2*a.direction(seed(key, "market", i), lm.D)
        for k, vector, dest in (("a", v, x), ("b", u@v, y)):
            e, w = prove(seed(key, k, i), vector)
            dest.append(e)
            cost += w
    order = np.random.default_rng(seed(key, "shuffle")).permutation(lm.N)
    return np.array(x), np.array(y)[order], u, np.eye(lm.N)[order].T, cost


@torch.no_grad()
def decode(m, rules):
    for k, w in rules.items():
        if k.endswith("+"):
            trials = lt.search(m, w, ("",)*EXTRA)
            labels, rotation, _ = trials.choose()
        else:
            record = m.judge(m.run(w))
            labels, rotation = record.labels, record.rotation
        yield k, rotation, labels


@torch.no_grad()
def bridges(pool, key, rules):
    seeds = [seed(key, "link", i, j) for i in range(COUNT) for j in DEPTH]
    cost = np.zeros(4, np.int64)
    truth, rotations, hits = [], {k:[] for k in rules}, {k:[] for k in rules}
    for off in range(0, len(seeds), lt.BATCH):
        batch = list(pool.map(link, seeds[off:off+lt.BATCH]))
        x, y, u, d, work = [np.stack(z) for z in zip(*batch, strict=True)]
        cost += work.sum(0)
        truth.extend(u)
        m = lm.Matcher(torch.from_numpy(x), torch.from_numpy(y))
        for k, v, labels in decode(m, rules):
            rotations[k].extend(v.numpy())
            hits[k].extend((d*labels.numpy()).sum((1, 2)).astype(int).tolist())
        if (off+len(batch))%144 == 0:
            print("maps", off+len(batch))
    shape = (COUNT, len(DEPTH), lm.D, lm.D)
    t = np.array(truth).reshape(shape)
    return t, {k:np.array(r).reshape(shape) for k, r in rotations.items()}, hits, cost.tolist()


def compose(r):
    chain = np.eye(lm.D)
    result = []
    for v in r:
        chain = v @ chain
        result.append(chain)
    return np.stack(result)


def score_school(task):
    key, i, truth, maps = task
    truth = compose(truth)
    actors = {k:compose(v) for k, v in maps.items()}
    actors.update(zero=np.zeros_like(truth), known=truth)
    results = {k:[] for k in actors}
    cost = np.zeros(4, np.int64)
    for j in DEPTH:
        row, _ = pb.one_school(seed(key, "final", i, j), truth[j-1], 28, 5, 25, 1)
        cost += row.pairs[0].cost
        for k, values in actors.items():
            h, _ = pr.trajectory(row, pr.baseline("coherent"), values[j-1]*(WEIGHT**j))
            results[k].append(row.solve(h, 16)[1].sum((0, 1)))
    return cost, results


def summarize(pool, key, truth, maps, hits):
    jobs = [(key, i, t, {k:v[i] for k, v in maps.items()}) for i, t in enumerate(truth)]
    rows = list(pool.map(score_school, jobs))
    references = np.stack([compose(r) for r in truth])
    summary = {}
    for k in rows[0][1]:
        cost = np.array([r[k] for _, r in rows])
        counts = cost[:, :, 0].tolist()
        record = dict(work=cost.sum((0, 1)).tolist(), counts=counts, passes=measure(counts, DEPTH))
        if k in maps:
            aligned = (maps[k]*truth).sum((2, 3))/lm.D
            chains = np.stack([compose(r) for r in maps[k]])
            match = (chains*references).sum((2, 3))/lm.D
            record.update(hits=hits[k], accuracy=sum(hits[k])/(len(hits[k])*lm.N),
                          alignment=float(aligned.mean()), chain=match.mean(0).tolist())
        summary[k] = record
    return summary, np.sum([c for c, _ in rows], axis=0).tolist()


def gates(summary, labels):
    data = dict(labels, zero="zero")
    result = {}
    for phase in ("direct", "rebuild"):
        for mode in lt.MODES:
            prefix = phase+"/"+mode+"/"
            refs = dict(data)
            refs[prefix+"local"] = "zero"
            result[phase+"/"+mode] = gate(summary, refs, prefix)
    return result


def main(key=lt.KEY):
    lock, dest = (HERE/f"link-{role}-{key}.json" for role in ("teachers", "scores"))
    if lock.exists() or dest.exists():
        raise FileExistsError("spent")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t = perf_counter()
    crew.kernel()
    provenance = start(["LESSON_LINKS.md"])
    writer = lt.Writer()
    traces = [writer.propose(key, i) for i in range(1, 7)] + [writer.propose(seed(key, "new"), 4)]
    print("scripts", round(perf_counter()-t, 1))
    record, rules = school.lock(key, traces)
    record.update(seed=key, provenance=provenance, draws=traces, setup=writer.setup,
                  torch=torch.__version__, seconds=perf_counter()-t)
    save(lock, record)
    print("lock", digest(record), len(rules), round(perf_counter()-t, 1))
    with ThreadPoolExecutor(6) as pool:
        truth, maps, hits, cost = bridges(pool, key, rules)
        print("built", cost, round(perf_counter()-t, 1))
        summary, source = summarize(pool, key, truth, maps, hits)
    status = gates(summary, record["labels"])
    save(dest, dict(lock=digest(record), summary=summary, gates=status, practice=cost,
                    source=source, seconds=perf_counter()-t))
    for label, k in dict(record["labels"], zero="zero", known="known").items():
        s = summary[k]
        print(label, round(s.get("accuracy", 0), 4), round(s.get("alignment", 0), 4),
              s["work"][0], [round(z["mean"], 4) for z in s["passes"].values()],
              s["passes"]["1"]["d"])
    print("passed", {k:v["passed"] for k,v in status.items()}, perf_counter()-t)


if __name__ == "__main__":
    main()
