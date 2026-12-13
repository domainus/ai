"""31C, public sufficient-statistic simulations. No language-model or solver outcomes."""

from hashlib import sha256
import json
from math import ceil, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from . import chain_bound, tracking as t
from .domain import HERE, seed


KEY = 8711
SIZE = 16384
CHAIN = 65536
PANELS = 4096
OUT = HERE / f"tracking-{KEY}.json"


def stream(*tags):
    return np.random.default_rng(seed("moving", KEY, *tags))


def stats(y):
    return dict(mean=float(y.mean()), se=float(y.std(ddof=1)/sqrt(len(y))),
                quantile=np.quantile(y, [.05, .5, .95]).tolist(),
                digest=sha256(np.asarray(y).tobytes()).hexdigest())


def tracking(d):
    runs = {}
    for a2, n, scale in [(.5, 128, d), (1, ceil(8*sqrt(d)), sqrt(d)),
                         (3, d.bit_length()-1, 1)]:
        rng = stream("axis", d, a2)
        a = sqrt(a2)
        u = t.run(t.spherical(d, SIZE, rng), a, a, d, n, rng)
        prediction = t.stationary(a2) if a2 <= 1 else t.onset(a2, 1.)
        runs[str(a2)] = dict(steps=n, forecast=prediction, **stats(scale*u**2))
        if a2 == 3:
            target = t.optimal(3)
            x = t.run(u, a, a*(1-target), d, 24, rng)
            runs["switch"] = dict(steps=n+24, forecast=target, **stats(x*x))
    return runs


def chain(n, reads):
    d = chain_bound.D
    rng = stream("links", n, reads)
    rows = []
    for r, corr in t.links(d, n, reads, CHAIN, rng):
        rows.append(dict(r=stats(r), corr=stats(corr), signed=int((corr >= .5).sum()),
                         absolute=int((np.abs(corr) >= .5).sum())))
    return dict(n=n, reads=reads, prediction=t.crossing(d, n, reads), stages=rows)


def static(k):
    """Compute S² without forming a population of d-component hidden parameters."""
    d = 2**k
    length = 2**(7*k//4-6)
    q = 2**(13*k//8-6)
    m = d*d // (96*length)
    rng = stream("pilot", d)
    shape = (PANELS, m)
    w = d*rng.beta(.5, (d-1)/2, shape)
    est = t.pilot(w, d, q, rng.standard_normal(shape), rng.chisquare(2*d-1, shape))
    return dict(d=d, worlds=m, length=length, pilot=q,
                equal=stats(t.strength(w, np.ones_like(w), d, length)**2),
                weighted=stats(t.strength(w, est, d, length-q)**2),
                known=stats(t.strength(w, w, d, length)**2))


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    begin = perf_counter()
    sources = [Path(__file__), Path(t.__file__), Path(chain_bound.__file__),
               HERE / "TRACKING_TRIAL.md", HERE / "domain.py"]
    report = dict(key=KEY, size=SIZE, chain_size=CHAIN, static_size=PANELS,
                  code={p.name: sha256(p.read_bytes()).hexdigest() for p in sources},
                  certificate=chain_bound.certificate(),
                  tracking={str(d): tracking(d) for d in (2048, 32768)},
                  chain=[chain(n, 4) for n in range(3, 9)] + [chain(10, 2)],
                  static=[static(k) for k in (24, 40)], seconds=perf_counter()-begin)
    with OUT.open("x") as dst:
        print(json.dumps(report, allow_nan=False, separators=(",", ":")), file=dst)
    print(OUT, report["seconds"])


if __name__ == "__main__":
    main()
