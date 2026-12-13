"""New raw links for the public whole-word predictions. Fixed-cost inference controls."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import cavity, consensus as c, consensus_forecast as a
from .domain import HERE, seed

KEY = 8332
OUT = HERE/f"consensus-{KEY}.json"
RULES = ("separate","joint","cavity")


def proposals(bits):
    yield bits.sum(-1).argmax(-1)
    counts = c.block_counts(bits).reshape(len(bits),-1)
    yield np.stack(np.unravel_index(counts.argmax(1),(c.M,)*c.K),1)
    del counts
    yield cavity.propagate(bits).argmax(-1)


def compare(calibration):
    start = perf_counter()
    record = json.loads(calibration)
    frozen = a.f.OUT.read_bytes()
    if record["key"]!=a.KEY or record["directions"]!=sha256(frozen).hexdigest():
        raise ValueError("direction lock")
    rng = np.random.default_rng(seed("link",KEY))
    n = a.f.REPS
    digest = sha256()
    table = []
    times = np.zeros(len(RULES))
    for flags in a.flags(json.loads(frozen)):
        digest.update(flags.tobytes())
        word = rng.integers(c.M,size=(n,c.K))
        common = rng.random((n,c.K,c.M,c.N))<c.P
        rows = []
        for nominated in flags.transpose(2,0,1):
            bits = common.copy()
            bits[np.arange(n)[:,None],np.arange(c.K),word] |= nominated[:,None,:]
            entries = []
            it = proposals(bits)
            for i in range(len(RULES)):
                tick = perf_counter()
                output = next(it)
                times[i] += perf_counter()-tick
                success = (output==word).sum(1)
                entries.append(np.bincount(success,minlength=c.K+1).tolist())
            rows.append(entries)
        table.append(rows)
    if digest.hexdigest()!=record["flag_sha"]:
        raise ValueError("teacher inputs changed")
    totals = np.asarray(table).sum(0)
    rates = totals[:,:,-1]/(len(table)*n)
    predicted = np.array([record["ideal_bounds"][k] for k in a.f.NAMES])
    error = np.maximum.reduce([predicted[:,0]-rates[:,1],rates[:,1]-predicted[:,1],
                               np.abs(rates[:,0]-predicted[:,2])])
    checks = dict(bounds=bool(np.max(error)<=record["radius"]),
                  late=all(rates[a.f.NAMES.index(k),1]-rates[a.f.NAMES.index(k),0]>.12
                           for k in ("G3","G6","First6")),
                  approximate=all(rates[a.f.NAMES.index(k),2]-rates[a.f.NAMES.index(k),0]>.08
                                  for k in ("G3","G6","First6")))
    return dict(key=KEY,forecast=sha256(calibration).hexdigest(),names=a.f.NAMES,rules=RULES,
                solved=table,rates=rates.tolist(),error=error.tolist(),checks=checks,
                times=times.tolist(),seconds=perf_counter()-start)


if __name__=="__main__":
    result = compare(a.OUT.read_bytes())
    with OUT.open("x") as dst:
        print(json.dumps(result,separators=(",",":"),allow_nan=False),file=dst)
    print(result["rates"],result["checks"],result["times"],result["seconds"])
