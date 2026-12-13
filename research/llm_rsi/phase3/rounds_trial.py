"""Public test of the critical curve and finite-batch separation."""
from hashlib import sha256
import json
from math import erfc, exp, pi, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from . import rounds as r
from .domain import HERE, seed


KEY, SIZE, COST = 8631, 32768, 6
OUT = HERE/f"rounds-{KEY}.json"
CASES = ((8192, 6), (65536, 8))
LENGTHS = (1, 2, 3, 6)


def predict(d, alpha, k):
    n = COST//k
    h = 1+alpha*n
    c = 1+1/h
    t = c*c*h**k/d
    if t < 1/1400:
        # Truncate w/(1+w) at degree 8 for w=t*Z^2. Absolute error <= 17!! t^9.
        term = result = t
        for odd in range(3, 16, 2):
            term *= -odd*t
            result += term
        return result/c
    z = sqrt(d/(2*h**k))/c
    return (1-sqrt(pi)*z*exp(z*z)*erfc(z))/c


def step(x, beta, d, rng, carry=True):
    """One-dimensional law after resolving parallel and perpendicular noise."""
    old = int(carry)
    scale = sqrt(beta/d)
    along = ((old+beta)*np.sqrt(x)+scale*rng.normal(size=len(x)))**2
    part = (old*np.sqrt(1-x)+scale*rng.normal(size=len(x)))**2
    other = scale**2*rng.chisquare(d-2, size=len(x)) if d > 2 else 0.
    return along/(along+part+other)


def panel(d, alpha, k):
    x0 = np.random.default_rng(seed("round-init", KEY, d)).beta(.5, (d-1)/2, SIZE)
    out = {}
    for name in ("momentum", "replace"):
        x = x0
        rng = np.random.default_rng(seed("round-noise", KEY, d, k))
        history = [x]
        for _ in range(k):
            x = step(x, alpha*(COST//k), d, rng, name == "momentum")
            history.append(x)
        out[name] = dict(means=[float(v.mean()) for v in history], sd=float(x.std(ddof=1)),
                         quartile=np.quantile(x, [.25, .5, .75]).tolist(),
                         digest=sha256(np.asarray(history).tobytes()).hexdigest())
    return dict(d=d, alpha=alpha, batches=k, forecast=predict(d, alpha, k), **out)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    sources = [Path(__file__), Path(r.__file__), HERE/"ROUNDS.md"]
    bounds = {str(d): [list(map(str, r.finite(d, al, COST, k))) for k in range(1, COST+1)]
              for d, al in CASES}
    rows = [panel(d, al, k) for d, al in CASES for k in LENGTHS]
    for row in rows:
        print(row["d"], row["batches"], row["forecast"],
              *(row[t]["means"][-1] for t in ("momentum", "replace")))
    record = dict(key=KEY, size=SIZE, bounds=bounds, rows=rows, seconds=perf_counter()-start,
                  code={p.name: sha256(p.read_bytes()).hexdigest() for p in sources})
    with OUT.open("x") as dst:
        print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=dst)


if __name__ == "__main__":
    main()
