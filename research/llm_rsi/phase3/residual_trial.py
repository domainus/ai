"""One public diagnostic. Independent errors and six rounds of live feedback."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import residual as u
from .domain import HERE, seed


KEY, D, COUNT, TRIALS = 8611, 36, 256, 4096
OUT = HERE/f"residual-{KEY}.json"
NAMES = ("uniform", "full", "root", "first", "start", "line", "optimal")
STEPS = 6
LEVELS = (.012, .04, .1)


def setup(g):
    a = np.diag(np.repeat([1., 1/16], [3*D//4, D//4]))
    identity = np.eye(D)
    b = (identity-np.linalg.matrix_power(identity-a, 2**g))@np.linalg.inv(a)
    return a, b, 2*identity-a


def condition(key, g, sigma):
    a, b, first = setup(g)
    t = u.shape(b)
    v = u.pair(g)
    eta = float(v["slope"]/(v["quadratic"]+sigma*sigma*v["penalty"]))
    fs = (b, b, b, first, np.eye(D), eta*b, u.oracle_multiplier(a, b, t, sigma))
    ts = (np.eye(D), u.shape(b, 1), t, t, t, t, t)
    rng = np.random.default_rng(seed("residual-conditional", key, g, str(sigma)))
    count = 0
    rows, summary = [], []
    for _ in range(TRIALS//64):
        noise = rng.normal(0., sigma/np.sqrt(D), (64, D, D))
        losses = [u.norm2(np.eye(D)-u.advance(b, f, design, design@a+noise)@a)
                  for f, design in zip(fs, ts, strict=True)]
        rows.append(np.stack(losses, axis=1))
        count += len(noise)
    assert count == TRIALS
    actual = np.concatenate(rows)
    for f, design, samples in zip(fs, ts, actual.T, strict=True):
        mean, var = u.moments(a, b, f, design, sigma)
        z = (samples.mean()-mean)*np.sqrt(TRIALS/var)
        summary.append(dict(predicted=mean, predicted_var=var, mean=samples.mean(),
                            variance=samples.var(ddof=1), standardized=z))
    return dict(g=g, sigma=sigma, eta=eta, threshold=float(np.sqrt(float(u.crossover(g)))),
                estimates=dict(zip(NAMES, summary, strict=True)))


def sym(x):
    return (x+x.swapaxes(-1, -2))/2


def clip(x, lower, upper):
    s, v = np.linalg.eigh(sym(x))
    return (v*np.clip(s, lower, upper)[..., None, :])@v.swapaxes(-1, -2)


def spectral(x):
    v = np.linalg.eigh(sym(x))[1][..., :D//4]
    return np.eye(D)+15*v@v.swapaxes(-1, -2)


def probes(b, name):
    if name in ("uniform", "pool", "known"):
        return np.broadcast_to(np.eye(D), b.shape)
    return u.shape(b, 1 if name == "full" else .5)


def run(a, sigma, key, name):
    # Same error array for each arm. History changes the mean observation.
    rng = np.random.default_rng(seed("residual-feedback", key, str(sigma)))
    identity = np.broadcast_to(np.eye(D), a.shape)
    b = first = identity
    xx, xy = np.zeros_like(a), np.zeros_like(a)
    rows = []
    for j in range(STEPS):
        t = probes(b, name)
        y = t@a+rng.normal(0., sigma/np.sqrt(D), a.shape)
        xx += t.swapaxes(-1, -2)@t
        xy += t.swapaxes(-1, -2)@y
        if name in ("pool", "known", "adaptive_pool", "adaptive_known"):
            fit = np.linalg.solve(xx, xy)
            if name in ("known", "adaptive_known"):
                b = spectral(fit)
            else:
                b = np.linalg.inv(clip(fit, 1/16, 2))
        else:
            f = {"start": identity, "first": first}.get(name, b)
            b = clip(u.advance(b, f, t, y), .5, 16)
        if j == 0:
            first = b
        rows.append(u.norm2(identity-b@a))
    return np.stack(rows, 1)


def feedback(key):
    rng = np.random.default_rng(seed("residual-orientation", key))
    v = np.linalg.qr(rng.normal(size=(COUNT, D, D//4)))[0]
    a = np.eye(D)-(15/16)*v@v.swapaxes(-1, -2)
    names = ("uniform", "full", "root", "first", "start", "pool", "adaptive_pool",
             "known", "adaptive_known")
    return [dict(sigma=s, risks={name: run(a, s, key, name).tolist() for name in names})
            for s in LEVELS]


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    files = [Path(__file__), Path(u.__file__), HERE/"RESIDUAL.md"]
    code = {p.name: sha256(p.read_bytes()).hexdigest() for p in files}
    conditional = [condition(KEY, g, s) for g in (3, 4, 5) for s in LEVELS]
    data = feedback(KEY)
    result = dict(key=KEY, code=code, conditional=conditional, feedback=data, seconds=perf_counter()-start)
    with OUT.open("x") as dst:
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=dst)
    for row in data:
        print(row["sigma"], {k:round(np.mean(v, 0)[-1], 6) for k, v in row["risks"].items()})
    print(max(abs(r["standardized"]) for row in conditional for r in row["estimates"].values()),
          result["seconds"])


if __name__ == "__main__":
    main()
